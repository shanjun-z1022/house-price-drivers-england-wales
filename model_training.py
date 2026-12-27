"""
Train, tune and evaluate the GLM and LGBM pipelines.

Run from the project root (needs ``data/prepared_v1.parquet``, see README)::

    python model_training.py                    # main analysis: full sample
    python model_training.py --sample post2008  # sensitivity: sales from 2008 on

The 80/20 train/test split is ID-based (hash of ``transactionid``), so a sale is in
the same set in both analyses. All CV splitters, subsamples and estimators use
``random_state=1209``. Results go to ``tables/``, ``figures/`` and ``models/``; the
sensitivity analysis writes to their ``post2008/`` subfolders.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # script run: save figures, never open windows

import pandas as pd
from sklearn.base import clone

from data.prepare import OUT_PATH
from feature_engineering.pipelines import FEATURES, TARGET
from modelling.evaluation import (
    calibration_by_group,
    evaluate_predictions,
    importance_comparison,
    lgbm_learning_curve,
    make_explainer,
    mean_abs_shap,
    partial_dependence,
    shap_observation,
    top_features,
)
from modelling.pipelines import RANDOM_STATE, make_lgbm_pipeline
from modelling.split import create_sample_split
from modelling.tuning import tune_glm, tune_lgbm
from plotting.model import (
    plot_learning_curve,
    plot_partial_dependence,
    plot_predicted_vs_actual,
    plot_shap_waterfalls,
)

ID_COLUMN = "transactionid"
TEST_SIZE = 0.2

# Known, harmless warnings: rare categories absent from a CV training fold are
# encoded as all zeros (handle_unknown="ignore"); deprecation notices from
# dalex (pkg_resources) and LightGBM (eval_set naming).
warnings.filterwarnings("ignore", message="Found unknown categories")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
TUNE_ROWS = 200_000  # CV subsample of the training set, for speed
EXPLAIN_ROWS = 20_000  # test subsample for dalex importance / PDP
MODEL_NAMES = ["GLM", "GLM splines", "LGBM"]
SAMPLES = ["full", "post2008"]


def load_split(
    sample: str = "full",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load the prepared data and make the 80/20 ID-based train/test split.

    ``sample="post2008"`` keeps only sales from 2008 on (both train and test), as a
    sensitivity analysis; ``post_2008`` itself is never a model feature.
    """
    cols = [ID_COLUMN, "post_2008"] + FEATURES + [TARGET]
    df = pd.read_parquet(OUT_PATH, columns=cols)
    df = df.dropna(subset=[TARGET])
    if sample == "post2008":
        df = df[df["post_2008"].astype(bool)]
    df["numberrooms_missing"] = df["numberrooms_missing"].astype(float)
    df = create_sample_split(df, ID_COLUMN, training_frac=1 - TEST_SIZE)
    train, test = df[df["sample"] == "train"], df[df["sample"] == "test"]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def final_hyperparameters(models: dict[str, Any]) -> pd.DataFrame:
    """Tuned hyperparameters of each fitted pipeline, as a tidy table."""
    keys = {
        "GLM": ["alpha", "l1_ratio"],
        "GLM splines": ["alpha", "l1_ratio"],
        "LGBM": ["learning_rate", "n_estimators", "num_leaves", "min_child_weight"],
    }
    rows = []
    for name, model in models.items():
        params = model.named_steps["model"].get_params()
        rows += [
            {"model": name, "parameter": k, "value": params[k]} for k in keys[name]
        ]
    return pd.DataFrame(rows)


def fit_or_load_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_dir: Path,
    table_dir: Path,
) -> dict[str, Any]:
    """
    Tune and fit the three pipelines, or load each if already fitted.

    Each fitted model is cached in ``model_dir`` (git-ignored). Delete a model's
    ``.joblib`` file to re-tune and refit only that model, or the folder for all.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: model_dir / f"{_slug(k)}.joblib" for k in MODEL_NAMES}

    # Tuning uses a random subsample of the training set only
    tune_idx = X_train.sample(
        n=min(TUNE_ROWS, len(X_train)), random_state=RANDOM_STATE
    ).index
    X_tune, y_tune = X_train.loc[tune_idx], y_train.loc[tune_idx]

    models: dict[str, Any] = {}
    for name in MODEL_NAMES:
        if paths[name].exists():
            print(f"Loading cached {name} from {paths[name]}", flush=True)
            models[name] = joblib.load(paths[name])
            continue
        print(f"Tuning {name}...", flush=True)
        if name == "LGBM":  # native categoricals, random search
            params, trials = tune_lgbm(X_tune, y_tune)
            model = make_lgbm_pipeline(**params)
        else:  # benchmark GLM (one-hot) or GLM with splines
            search, trials = tune_glm(X_tune, y_tune, spline=name == "GLM splines")
            model = clone(search.best_estimator_)  # unfitted, tuned params
        trials.to_csv(table_dir / f"{_slug(name)}_tuning.csv", index=False)
        print(f"Refitting {name} on the full training set...", flush=True)
        model.fit(X_train, y_train)
        joblib.dump(model, paths[name])
        models[name] = model
    return models


def main(sample: str = "full") -> None:
    """Run the full modelling workflow for one sample (``full`` or ``post2008``)."""
    sub = "" if sample == "full" else sample
    table_dir = Path("tables") / sub
    fig_dir = Path("figures") / sub
    model_dir = Path("models") / sub
    table_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sample: {sample}. Loading data and splitting by transaction ID...")
    X_train, X_test, y_train, y_test = load_split(sample)
    print(f"Train rows: {len(X_train):,}, test rows: {len(X_test):,}", flush=True)

    models = fit_or_load_models(X_train, y_train, model_dir, table_dir)
    final_hyperparameters(models).to_csv(
        table_dir / "final_hyperparameters.csv", index=False
    )

    preds = {k: m.predict(X_test) for k, m in models.items()}
    metrics = pd.DataFrame(
        {
            k: evaluate_predictions(
                pd.DataFrame({"actual": y_test.to_numpy(), "pred": v}),
                "actual",
                preds_column="pred",
            )[0]
            for k, v in preds.items()
        }
    ).T
    metrics.to_csv(table_dir / "model_metrics.csv")
    print(metrics)

    plot_predicted_vs_actual(
        y_test, preds, save_path=fig_dir / "predicted_vs_actual.png"
    )

    # Interpretation on a test subsample
    Xe = X_test.sample(n=min(EXPLAIN_ROWS, len(X_test)), random_state=RANDOM_STATE)
    ye = y_test.loc[Xe.index]
    explainers = {k: make_explainer(m, Xe, ye, k) for k, m in models.items()}
    # Permutation importance: ranks the features for the PDPs; saved as a table
    importance = {k: top_features(e) for k, e in explainers.items()}
    for name, imp in importance.items():
        imp.to_csv(table_dir / f"importance_{_slug(name)}.csv", index=False)

    top5 = importance["LGBM"]["variable"].head(5).tolist()  # LGBM top 5 for all
    profiles = {k: partial_dependence(e, top5) for k, e in explainers.items()}
    plot_partial_dependence(profiles, top5, fig_dir / "partial_dependence.png")
    plot_partial_dependence(  # compact two-column version for the report
        profiles, top5, fig_dir / "partial_dependence_grid.png", ncols=2
    )

    # LGBM learning curve (convergence / overfitting check)
    print("Recording LGBM learning curve...", flush=True)
    evals, n_tuned = lgbm_learning_curve(models["LGBM"], X_train, y_train)
    plot_learning_curve(evals, n_tuned, fig_dir / "lgbm_learning_curve.png")
    curve = pd.DataFrame(
        {k: evals[k]["gamma_deviance"] for k in ["train", "validation"]}
    )
    curve.index = curve.index + 1  # number of trees
    curve.index.name = "n_trees"
    curve.to_csv(table_dir / "lgbm_learning_curve.csv")

    # SHAP decomposition of the first test-set sale (dalex, mean baseline)
    row = X_test.iloc[[0]]
    decompositions = {k: shap_observation(e, row) for k, e in explainers.items()}
    for k, (contrib, _, _) in decompositions.items():
        contrib.to_csv(table_dir / f"shap_first_test_row_{_slug(k)}.csv", index=False)
    actual = y_test.iloc[0]
    plot_shap_waterfalls(
        decompositions,
        f"SHAP decomposition of the first test-set sale (actual £{actual:,.0f}/m²)",
        fig_dir / "shap_first_test_row.png",
    )
    plot_shap_waterfalls(  # compact P1 vs P2 version for the report
        {k: decompositions[k] for k in ["GLM", "LGBM"]},
        f"First test-set sale (actual £{actual:,.0f}/m²)",
        fig_dir / "shap_first_test_row_p1_p2.png",
        horizontal=True,
    )

    # Mean actual vs predicted price by local authority (smallest authorities first)
    calib = calibration_by_group(y_test, preds, X_test["LAD23NM"])
    calib.to_csv(table_dir / "calibration_by_lad.csv")

    # Feature importance tables (no plots): mean |SHAP| and permutation RMSE
    for name, expl in explainers.items():
        shap_imp = mean_abs_shap(expl, Xe)
        shap_imp.to_csv(table_dir / f"shap_{_slug(name)}.csv", index=False)
        importance_comparison(importance[name], shap_imp).to_csv(
            table_dir / f"importance_comparison_{_slug(name)}.csv", index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--sample",
        choices=SAMPLES,
        default="full",
        help="full = main analysis; post2008 = sensitivity on sales from 2008 on",
    )
    main(parser.parse_args().sample)
