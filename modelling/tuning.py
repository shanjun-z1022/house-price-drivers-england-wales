"""Hyperparameter tuning with k-fold cross-validation."""

from __future__ import annotations

from typing import Any

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)

from feature_engineering import make_preprocessor
from modelling.pipelines import LGBM_FIXED, RANDOM_STATE, make_glm_pipeline

# Regularisation grid for the GLM (glum penalty: alpha * [l1_ratio * |b|_1
# + (1 - l1_ratio) / 2 * |b|_2^2], applied to the scaled/one-hot features).
# - alpha: log-spaced from 1e-6 to 1e-2. glum's objective is the *mean* deviance,
#   so with millions of rows the data term dominates and only small alphas matter;
#   1e-6 is close to unpenalised, while 1e-2 shrinks the many LAD and year dummies
#   strongly. If the best value sits on either edge, the grid should be widened.
# - l1_ratio: 0 = ridge (shrinks, keeps all dummies), 1 = lasso (drops weak
#   levels, e.g. thin local authorities), 0.5 = elastic net in between. Three
#   points cover the range cheaply (15 fits x 5 folds); finer steps rarely matter.
GLM_GRID = {
    "model__alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
    "model__l1_ratio": [0.0, 0.5, 1.0],
}

# Random-search space for the LGBM (20 draws, see ``tune_lgbm``).
# - learning_rate: 0.02-0.2 spans slow-and-accurate to fast. Smaller rates
#   generalise better but need more trees. Values above ~0.2 tend to overshoot.
# - n_estimators is not searched: it is set to a large cap and early stopping
#   picks the number of trees for each setting, which shrinks the search space.
# - num_leaves: 15-255 sets tree complexity (interaction depth). Our features are
#   mostly categorical with 361 local authorities, so large trees can capture
#   area x year x type interactions; the small end guards against overfitting.
#   Powers of two minus one (2^k - 1) are the usual convention.
# - min_child_weight: minimum sum of hessian per leaf. For the gamma objective the
#   hessian is not a row count, so the useful scale is unclear a priori; a
#   log-spaced range (1e-3 to 100) lets the search find it. Larger values give
#   smoother, more conservative leaves.
LGBM_SPACE = {
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "num_leaves": [15, 31, 63, 127, 255],
    "min_child_weight": [1e-3, 1e-1, 1.0, 10.0, 100.0],
}

MAX_ESTIMATORS = 3000  # large cap; early stopping decides the actual number
EARLY_STOPPING_ROUNDS = 50


def tune_glm(
    X: pd.DataFrame, y: pd.Series, spline: bool = False, n_splits: int = 5
) -> tuple[GridSearchCV, pd.DataFrame]:
    """Grid search alpha and l1_ratio by CV gamma deviance; returns refit search."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_glm_pipeline(spline=spline),
        GLM_GRID,
        scoring="neg_mean_gamma_deviance",
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=2,
    )
    search.fit(X, y)
    return search, pd.DataFrame(search.cv_results_)


def tune_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = 20,
    n_splits: int = 5,
    es_frac: float = 0.1,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Random search over the LGBM hyperparameters with early stopping.

    ``es_frac`` of the data is held out as an early-stopping set, disjoint from the rows
    used in the k-fold CV, so the CV scores are not affected by it. The preprocessor is
    fitted once on the CV part (for the LGBM it only learns the category levels).
    ``n_estimators`` is set to ``MAX_ESTIMATORS`` and early stopping picks the tree
    count in each fit.

    Returns the best parameters, including ``n_estimators`` (the best iteration of the
    refit), and the table of all CV results.
    """
    X_cv, X_es, y_cv, y_es = train_test_split(
        X, y, test_size=es_frac, random_state=RANDOM_STATE
    )
    prep = make_preprocessor("lgbm").fit(X_cv)
    X_cv_t, X_es_t = prep.transform(X_cv), prep.transform(X_es)

    lgbm = LGBMRegressor(
        objective="gamma",
        n_estimators=MAX_ESTIMATORS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=RANDOM_STATE,
        verbose=-1,
        **LGBM_FIXED,
    )
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        lgbm,
        LGBM_SPACE,
        n_iter=n_iter,
        scoring="neg_mean_gamma_deviance",
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
    )
    search.fit(X_cv_t, y_cv, eval_set=[(X_es_t, y_es)])

    best = dict(search.best_params_)
    best["n_estimators"] = int(search.best_estimator_.best_iteration_)
    return best, pd.DataFrame(search.cv_results_)
