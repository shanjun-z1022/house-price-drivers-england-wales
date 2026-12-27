"""Unit tests for the evaluation helpers."""

import numpy as np
import pandas as pd
import pytest

from modelling.evaluation import (
    calibration_by_group,
    evaluate_predictions,
)


def test_evaluate_predictions_perfect_fit() -> None:
    df = pd.DataFrame({"y": [100.0, 200.0, 300.0], "p": [100.0, 200.0, 300.0]})
    out = evaluate_predictions(df, "y", preds_column="p")[0]
    assert out["bias"] == pytest.approx(0.0)
    assert out["deviance"] == pytest.approx(0.0)
    assert out["d2"] == pytest.approx(1.0)
    assert out["mae"] == pytest.approx(0.0)


def test_evaluate_predictions_mean_prediction_has_zero_d2() -> None:
    df = pd.DataFrame({"y": [100.0, 200.0, 300.0], "p": [200.0] * 3})
    out = evaluate_predictions(df, "y", preds_column="p")[0]
    assert out["d2"] == pytest.approx(0.0)
    assert out["bias"] == pytest.approx(0.0)


def test_evaluate_predictions_requires_predictions() -> None:
    df = pd.DataFrame({"y": [1.0, 2.0]})
    with pytest.raises(ValueError):
        evaluate_predictions(df, "y")


def test_calibration_by_group() -> None:
    y = pd.Series([1.0, 3.0, 10.0])
    groups = pd.Series(["a", "a", "b"])
    out = calibration_by_group(y, {"m": np.array([2.0, 2.0, 8.0])}, groups)
    assert out.loc["a", "n"] == 2
    assert out.loc["a", "actual"] == pytest.approx(2.0)
    assert out.loc["b", "m"] == pytest.approx(8.0)
