"""Tests for the chronological splits (src/data/split.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.data.preprocess import TARGET_COLUMN
from src.data.split import (
    MonthlySplit,
    describe,
    holdout_split,
    month_index,
    recent_holdout_split,
)
from src.features.build_features import FlightFeatures


@pytest.fixture
def flights():
    """Two flights per month, Jan-Jun 2022, deliberately NOT in date order."""
    dates = [f"2022-{month:02d}-{day:02d}" for month in range(1, 7) for day in (1, 28)]
    order = np.random.default_rng(0).permutation(len(dates))
    n = len(dates)
    return pd.DataFrame(
        {
            "FL_DATE": [dates[i] for i in order],
            "OP_UNIQUE_CARRIER": ["AA", "DL"] * (n // 2),
            "ORIGIN": ["JFK", "LAX"] * (n // 2),
            "ORIGIN_CITY_NAME": ["New York, NY", "Los Angeles, CA"] * (n // 2),
            "DEST": ["LAX", "JFK"] * (n // 2),
            "DEST_CITY_NAME": ["Los Angeles, CA", "New York, NY"] * (n // 2),
            "DAY_OF_WEEK": [1, 5] * (n // 2),
            "CRS_DEP_TIME": [900, 1700] * (n // 2),
            "CRS_ARR_TIME": [1200, 2000] * (n // 2),
            "DISTANCE": [2475.0] * n,
            TARGET_COLUMN: [1, 2, 3, 1] * (n // 4),
        }
    )


def months_of(flights, positions=None):
    rows = flights if positions is None else flights.iloc[positions]
    return sorted(set(pd.to_datetime(rows["FL_DATE"]).dt.month))


# --- month_index ------------------------------------------------------------


def test_month_index_orders_across_years():
    flights = pd.DataFrame({"FL_DATE": ["2022-12-31", "2023-01-01", "2022-01-15"]})
    december, january, early = month_index(flights)
    assert early < december < january
    assert january - december == 1


def test_month_index_accepts_datetime_column():
    """features.parquet stores FL_DATE as datetime64, flights_clean as text."""
    text = pd.DataFrame({"FL_DATE": ["2022-03-05"]})
    dates = pd.DataFrame({"FL_DATE": pd.to_datetime(["2022-03-05"])})
    assert month_index(text) == month_index(dates)


def test_month_index_rejects_invalid_dates():
    with pytest.raises(ValueError, match="invalid date"):
        month_index(pd.DataFrame({"FL_DATE": ["2022-01-01", "not a date"]}))


# --- holdout_split ----------------------------------------------------------


def test_holdout_split_last_month_is_test(flights):
    train, test = holdout_split(flights, test_months=1)
    assert months_of(train) == [1, 2, 3, 4, 5]
    assert months_of(test) == [6]
    assert len(train) + len(test) == len(flights)


def test_holdout_split_several_months(flights):
    train, test = holdout_split(flights, test_months=2)
    assert months_of(test) == [5, 6]
    assert (
        pd.to_datetime(train["FL_DATE"]).max() < pd.to_datetime(test["FL_DATE"]).min()
    )


def test_holdout_split_keeps_row_order(flights):
    train, test = holdout_split(flights)
    assert list(train.index) == sorted(train.index)
    assert list(test.index) == sorted(test.index)


@pytest.mark.parametrize("test_months", [0, 6, 7])
def test_holdout_split_rejects_bad_sizes(flights, test_months):
    with pytest.raises(ValueError, match="test_months"):
        holdout_split(flights, test_months=test_months)


# --- recent_holdout_split ---------------------------------------------------


def test_recent_holdout_split_without_minimum_is_holdout_split(flights):
    train, test, n_months = recent_holdout_split(flights, test_months=2)
    expected_train, expected_test = holdout_split(flights, test_months=2)
    assert n_months == 2
    assert list(test.index) == list(expected_test.index)
    assert list(train.index) == list(expected_train.index)


def test_recent_holdout_split_grows_until_the_minimum(flights):
    # 2 flights per month: 5 flights need 3 months
    train, test, n_months = recent_holdout_split(
        flights, test_months=1, min_test_rows=5
    )
    assert n_months == 3
    assert months_of(test) == [4, 5, 6]
    assert months_of(train) == [1, 2, 3]


def test_recent_holdout_split_keeps_training_months(flights):
    # The minimum can't be reached: stop with min_train_months months left
    train, _, n_months = recent_holdout_split(
        flights, test_months=1, min_test_rows=1_000, min_train_months=2
    )
    assert months_of(train) == [1, 2]
    assert n_months == 4


@pytest.mark.parametrize("test_months", [0, 6])
def test_recent_holdout_split_rejects_bad_sizes(flights, test_months):
    with pytest.raises(ValueError, match="test_months"):
        recent_holdout_split(flights, test_months=test_months)


# --- MonthlySplit -----------------------------------------------------------


def test_monthly_split_expanding_window(flights):
    folds = list(MonthlySplit(n_splits=3).split(flights))
    assert len(folds) == 3
    assert [months_of(flights, train) for train, _ in folds] == [
        [1, 2, 3],
        [1, 2, 3, 4],
        [1, 2, 3, 4, 5],
    ]
    assert [months_of(flights, val) for _, val in folds] == [[4], [5], [6]]


def test_monthly_split_validation_always_after_training(flights):
    dates = pd.to_datetime(flights["FL_DATE"])
    for train, val in MonthlySplit(n_splits=4).split(flights):
        assert dates.iloc[train].max() < dates.iloc[val].min()
        assert not set(train) & set(val)


def test_monthly_split_several_validation_months(flights):
    folds = list(MonthlySplit(n_splits=2, val_months=2).split(flights))
    assert [months_of(flights, val) for _, val in folds] == [[3, 4], [5, 6]]
    assert [months_of(flights, train) for train, _ in folds] == [
        [1, 2],
        [1, 2, 3, 4],
    ]


def test_monthly_split_needs_enough_months(flights):
    with pytest.raises(ValueError, match="need at least 7 months"):
        list(MonthlySplit(n_splits=6).split(flights))


def test_monthly_split_rejects_bad_arguments():
    with pytest.raises(ValueError):
        MonthlySplit(n_splits=0)
    with pytest.raises(ValueError):
        MonthlySplit(val_months=0)


def test_get_n_splits():
    assert MonthlySplit(n_splits=4).get_n_splits() == 4


# --- works with sklearn -----------------------------------------------------


def test_cross_val_score_with_pipeline(flights):
    pipeline = Pipeline([("features", FlightFeatures()), ("model", DummyClassifier())])
    scores = cross_val_score(
        pipeline, flights, flights[TARGET_COLUMN], cv=MonthlySplit(n_splits=3)
    )
    assert len(scores) == 3


def test_grid_search_with_pipeline(flights):
    pipeline = Pipeline([("features", FlightFeatures()), ("model", DummyClassifier())])
    search = GridSearchCV(
        pipeline,
        {"model__strategy": ["most_frequent", "stratified"]},
        cv=MonthlySplit(n_splits=2),
    )
    search.fit(flights, flights[TARGET_COLUMN])
    assert search.best_params_["model__strategy"] in {"most_frequent", "stratified"}


def test_describe(flights):
    text = describe(flights, n_splits=3)
    assert "test 2022-06..2022-06" in text
    assert "fold 1: train 2022-01..2022-02" in text
    assert "val 2022-05..2022-05" in text
