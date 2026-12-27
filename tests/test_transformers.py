"""Unit tests for the custom transformers."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import MinMaxScaler

from feature_engineering.transformers import SimpleMinMaxScaler


@pytest.mark.parametrize(
    "X_train, X_new, expected",
    [
        # basic single column
        ([[0.0], [5.0], [10.0]], [[0.0], [5.0], [10.0]], [[0.0], [0.5], [1.0]]),
        # constant column maps to 0 (no division by zero)
        ([[3.0], [3.0]], [[3.0], [3.0]], [[0.0], [0.0]]),
        # negative values
        ([[-2.0], [2.0]], [[-2.0], [0.0], [2.0]], [[0.0], [0.5], [1.0]]),
        # new data outside the training range is not clipped
        ([[0.0], [10.0]], [[-10.0], [20.0]], [[-1.0], [2.0]]),
        # two columns scaled independently
        ([[0.0, 100.0], [1.0, 200.0]], [[0.5, 150.0]], [[0.5, 0.5]]),
    ],
)
def test_simple_minmax_scaler(
    X_train: list[list[float]],
    X_new: list[list[float]],
    expected: list[list[float]],
) -> None:
    out = SimpleMinMaxScaler().fit(X_train).transform(X_new)
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("seed", [0, 1, 1209])
def test_matches_sklearn_minmax(seed: int) -> None:
    X = np.random.default_rng(seed).normal(size=(50, 3))
    ours = SimpleMinMaxScaler().fit_transform(X)
    np.testing.assert_allclose(ours, MinMaxScaler().fit_transform(X))


def test_transform_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        SimpleMinMaxScaler().transform([[1.0]])


def test_wrong_number_of_features_raises() -> None:
    scaler = SimpleMinMaxScaler().fit([[0.0, 1.0], [1.0, 2.0]])
    with pytest.raises(ValueError):
        scaler.transform([[0.0]])
