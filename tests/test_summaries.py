"""Unit tests for the city summaries."""

import pandas as pd
import pytest

from preprocessing.summaries import city_labels, median_by_city_year


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year": [2000, 2000, 2000, 2001, 2001],
            "LAD23NM": ["Camden", "York", "Bristol, City of", "York", "Leeds"],
            "is_london": [True, False, False, False, False],
            "price": [500.0, 100.0, 200.0, 300.0, 999.0],
        }
    )


def test_city_labels() -> None:
    out = city_labels(_df())
    assert out.tolist()[:4] == ["London", "York", "Bristol", "York"]
    assert pd.isna(out.iloc[4])  # Leeds is not one of the cities


def test_median_by_city_year() -> None:
    out = median_by_city_year(_df(), "price")
    assert out.loc[2000, "London"] == pytest.approx(500.0)
    assert out.loc[2001, "York"] == pytest.approx(300.0)
    assert "Leeds" not in out.columns
