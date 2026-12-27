"""Custom scikit-learn transformers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class SimpleMinMaxScaler(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """
    Rescale each feature to ``[0, 1]`` using the training min and max.

    A simplified re-implementation of ``sklearn.preprocessing.MinMaxScaler``. Constant
    columns are mapped to 0. Values outside the training range are not clipped, so
    unseen data can fall outside ``[0, 1]``.
    """

    def fit(self, X: npt.ArrayLike, y: object = None) -> SimpleMinMaxScaler:
        """Learn the per-column minimum and range."""
        X = check_array(X, dtype=float)
        self.min_ = X.min(axis=0)
        range_ = X.max(axis=0) - self.min_
        self.range_ = np.where(range_ == 0, 1.0, range_)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Apply the learned rescaling."""
        check_is_fitted(self, ["min_", "range_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        return np.asarray((X - self.min_) / self.range_, dtype=float)

    def get_feature_names_out(self, input_features: object = None) -> object:
        """Return the input feature names unchanged."""
        return input_features
