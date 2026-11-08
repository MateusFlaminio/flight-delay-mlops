import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.data.preprocess import REQUIRED_RAW_COLUMNS, TARGET_COLUMN, preprocess_file
from src.features import build_features
from src.features.build_features import (
    BUILDER_FILENAME,
    CATEGORICAL_FEATURES,
    DATE_COLUMN,
    FEATURE_NAMES,
    ROW_FEATURES,
    TRAFFIC_FEATURES,
    UNKNOWN_CODE,
    FlightFeatures,
    clean_code,
    date_format_counts,
    date_time_problems,
    hhmm_to_minutes,
    state_code,
)

LEAK_COLUMNS = ["DEP_DELAY_GROUP", "ARR_DELAY_GROUP"]


@pytest.fixture
def flights():
    """Three clean flights, as they come out of preprocess.py."""
    return pd.DataFrame(
        {
            "FL_DATE": ["2022-01-01", "2022-06-15", "2022-12-31"],
            "OP_UNIQUE_CARRIER": ["AA", "DL", "AA"],
            "ORIGIN": ["JFK", "LAX", "JFK"],
            "ORIGIN_CITY_NAME": ["New York, NY", "Los Angeles, CA", "New York, NY"],
            "DEST": ["LAX", "JFK", "SFO"],
            "DEST_CITY_NAME": ["Los Angeles, CA", "New York, NY", "San Francisco, CA"],
            "CRS_DEP_TIME": [0, 930, 2359],
            "DISTANCE": [2475.0, 2475.0, 2586.0],
            "DEP_DELAY_GROUP": [0.0, 2.0, -1.0],
            "ARR_DELAY_GROUP": [0.0, 4.0, -1.0],
            TARGET_COLUMN: [1, 3, 0],
        }
    )


@pytest.fixture
def unseen_flight():
    """carrier, origina and destination not in training data!"""
    return {
        "FL_DATE": "2023-03-10",
        "OP_UNIQUE_CARRIER": "UA",
        "ORIGIN": "ORD",
        "ORIGIN_CITY_NAME": "Chicago, IL",
        "DEST": "MIA",
        "DEST_CITY_NAME": "Miami, FL",
        "CRS_DEP_TIME": 1200,
        "DISTANCE": 1197.0,
    }


@pytest.fixture
def builder(flights):
    return FlightFeatures().fit(flights)


# --- helper functions -------------------------------------------------------


@pytest.mark.parametrize(
    "hhmm, minutes",
    [(0, 0), (5, 5), (30, 30), (930, 570), (1234, 754), (2359, 1439), ("0930", 570)],
)
def test_hhmm_to_minutes(hhmm, minutes):
    assert hhmm_to_minutes(pd.Series([hhmm])).iloc[0] == minutes


def test_hhmm_to_minutes_wraps_2400_to_midnight():
    assert hhmm_to_minutes(pd.Series([2400])).iloc[0] == 0


def test_hhmm_to_minutes_invalid_is_nan():
    assert np.isnan(hhmm_to_minutes(pd.Series(["abc"])).iloc[0])


def test_state_code():
    cities = pd.Series(["Allentown/Bethlehem/Easton, PA", "New York, NY"])
    assert state_code(cities).tolist() == ["PA", "NY"]


def test_clean_code():
    assert clean_code(pd.Series([" aa ", "jfk"])).tolist() == ["AA", "JFK"]


# --- output schema ----------------------------------------------------------


def test_transform_returns_feature_names_in_order(builder, flights):
    table = builder.transform(flights)
    assert list(table.columns) == FEATURE_NAMES
    assert list(builder.get_feature_names_out()) == FEATURE_NAMES
    assert len(table) == len(flights)


def test_transform_dtypes_are_numeric(builder, flights):
    table = builder.transform(flights)
    for column in ROW_FEATURES + TRAFFIC_FEATURES:
        assert table[column].dtype == np.float32, column
    for column in CATEGORICAL_FEATURES:
        assert table[column].dtype == np.int16, column


# --- data leakage -----------------------------------------------------------


def test_no_leakage_columns_in_output(builder, flights):
    table = builder.transform(flights)
    for column in LEAK_COLUMNS + [TARGET_COLUMN, DATE_COLUMN]:
        assert column not in table.columns


def test_output_does_not_depend_on_leak_columns(builder, flights):
    """Changing post-departure info or the label must not change the features."""
    tampered = flights.copy()
    tampered[LEAK_COLUMNS] = 99.0
    tampered[TARGET_COLUMN] = 0
    pd.testing.assert_frame_equal(
        builder.transform(flights), builder.transform(tampered)
    )


def test_transform_works_without_leak_columns(builder, flights):
    """At inference time (API) the leak columns and the label do not exist."""
    request = flights.drop(columns=LEAK_COLUMNS + [TARGET_COLUMN])
    pd.testing.assert_frame_equal(
        builder.transform(flights), builder.transform(request)
    )


# --- learned state (fit) ----------------------------------------------------


def test_codes_are_sorted_alphabetically(builder):
    assert builder.codes_["ORIGIN"] == {"JFK": 0, "LAX": 1}
    assert builder.codes_["DEST"] == {"JFK": 0, "LAX": 1, "SFO": 2}
    assert builder.codes_["OP_UNIQUE_CARRIER"] == {"AA": 0, "DL": 1}
    assert builder.codes_["DEST_STATE"] == {"CA": 0, "NY": 1}


def test_traffic_shares(builder):
    assert builder.traffic_["ORIGIN"] == pytest.approx({"JFK": 2 / 3, "LAX": 1 / 3})
    for side in ("ORIGIN", "DEST"):
        assert sum(builder.traffic_[side].values()) == pytest.approx(1.0)


def test_unseen_categories_get_fallback_values(builder, unseen_flight):
    row = builder.transform([unseen_flight]).iloc[0]
    for column in CATEGORICAL_FEATURES:
        assert row[column] == UNKNOWN_CODE, column
    assert row["ORIGIN_TRAFFIC"] == 0.0
    assert row["DEST_TRAFFIC"] == 0.0


# --- row features -----------------------------------------------------------


def test_row_feature_values(builder, flights):
    row = builder.transform(flights).iloc[1]  # 2022-06-15, 09:30
    assert row["DEP_MINUTE"] == 570
    assert row["DEP_HOUR"] == 9
    assert row["DAY"] == 15
    assert row["MONTH"] == 6
    assert row["DISTANCE"] == 2475.0


def test_cyclic_encoding_at_start_of_cycle(builder, flights):
    row = builder.transform(flights).iloc[0]  # 2022-01-01, 00:00
    for prefix in ("DEP", "DAY", "MONTH"):
        assert row[f"{prefix}_SIN"] == pytest.approx(0.0, abs=1e-6)
        assert row[f"{prefix}_COS"] == pytest.approx(1.0, abs=1e-6)


def test_cyclic_encoding_is_on_unit_circle(builder, flights):
    table = builder.transform(flights)
    for prefix in ("DEP", "DAY", "MONTH"):
        radius = table[f"{prefix}_SIN"] ** 2 + table[f"{prefix}_COS"] ** 2
        np.testing.assert_allclose(radius, 1.0, rtol=1e-5)


def test_row_order_kept_with_custom_index(builder, flights):
    shuffled = flights.iloc[[2, 0, 1]].set_index(pd.Index([30, 10, 20]))
    expected = builder.transform(flights).iloc[[2, 0, 1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(builder.transform(shuffled), expected)


# --- single API request -----------------------------------------------------


def test_transform_single_dict_and_list_of_one(builder, flights):
    request = flights.drop(columns=LEAK_COLUMNS + [TARGET_COLUMN]).iloc[0].to_dict()
    from_dict = builder.transform(request)
    from_list = builder.transform([request])
    assert len(from_dict) == 1
    pd.testing.assert_frame_equal(from_dict, from_list)
    pd.testing.assert_frame_equal(from_dict, builder.transform(flights).iloc[[0]])


# --- persistence and pipeline -----------------------------------------------


def test_joblib_round_trip(builder, flights, unseen_flight, tmp_path):
    path = tmp_path / BUILDER_FILENAME
    joblib.dump(builder, path)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(loaded.transform(flights), builder.transform(flights))
    pd.testing.assert_frame_equal(
        loaded.transform([unseen_flight]), builder.transform([unseen_flight])
    )


def test_works_as_first_step_of_pipeline(flights):
    pipeline = Pipeline([("features", FlightFeatures()), ("model", DummyClassifier())])
    pipeline.fit(flights, flights[TARGET_COLUMN])
    assert len(pipeline.predict(flights)) == len(flights)


# --- CLI (main) -------------------------------------------------------------


def test_main_writes_features_and_builder(flights, tmp_path, monkeypatch):
    input_path = tmp_path / "flights_clean.parquet"
    output_path = tmp_path / "out" / "features.parquet"
    flights.to_parquet(input_path, index=False)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(input_path), str(output_path)]
    )

    build_features.main()

    table = pd.read_parquet(output_path)
    assert list(table.columns) == FEATURE_NAMES + [DATE_COLUMN, TARGET_COLUMN]
    assert len(table) == len(flights)
    assert table[TARGET_COLUMN].tolist() == flights[TARGET_COLUMN].tolist()
    assert pd.api.types.is_datetime64_any_dtype(table[DATE_COLUMN])

    loaded = joblib.load(output_path.parent / BUILDER_FILENAME)
    assert isinstance(loaded, FlightFeatures)


# --- raw BTS date format ----------------------------------------------------


def to_bts_dates(flights):
    """Same flights, FL_DATE written like the raw BTS export: '1/3/2022 12:00:00 AM'."""
    raw = flights.copy()
    dates = pd.to_datetime(raw["FL_DATE"])
    raw["FL_DATE"] = [f"{d.month}/{d.day}/{d.year} 12:00:00 AM" for d in dates]
    return raw


def test_bts_date_format_gives_same_features(builder, flights):
    """Regression: BTS dates used to become NaN in DAY/MONTH and their sin/cos."""
    table = builder.transform(to_bts_dates(flights))
    assert not table.isna().any().any()
    pd.testing.assert_frame_equal(table, builder.transform(flights))


def test_invalid_date_raises_instead_of_nan(builder, flights):
    broken = flights.copy()
    broken.loc[1, "FL_DATE"] = "not a date"
    with pytest.raises(ValueError, match="invalid date"):
        builder.transform(broken)


def test_raw_csv_to_features_end_to_end(flights, tmp_path, monkeypatch):
    """raw BTS csv -> preprocess.py -> build_features.py, no notebook involved."""
    raw = to_bts_dates(flights)
    raw["DAY_OF_WEEK"] = 1
    raw["CRS_ARR_TIME"] = 1200
    raw["CANCELLED"] = 0.0
    raw["DIVERTED"] = 0.0
    raw_path = tmp_path / "raw.csv"
    raw[list(REQUIRED_RAW_COLUMNS)].to_csv(raw_path, index=False)

    clean_path = tmp_path / "flights_clean.parquet"
    features_path = tmp_path / "features.parquet"
    preprocess_file(raw_path, clean_path)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(clean_path), str(features_path)]
    )
    build_features.main()

    table = pd.read_parquet(features_path)
    assert len(table) == len(flights)
    assert not table[FEATURE_NAMES].isna().any().any()
    assert table[DATE_COLUMN].tolist() == pd.to_datetime(flights["FL_DATE"]).tolist()


# --- date / time checks -----------------------------------------------------


@pytest.mark.parametrize("bad", [1275, 2500, -5, "abc", None])
def test_hhmm_to_minutes_malformed_is_nan(bad):
    """1275 used to become 12:75 -> 13:15 silently."""
    assert np.isnan(hhmm_to_minutes(pd.Series([bad], dtype=object)).iloc[0])


def test_date_time_problems_empty_for_clean_flights(flights):
    assert date_time_problems(flights).empty
    assert date_time_problems(to_bts_dates(flights)).empty


def test_date_time_problems_reports_each_bad_row(flights):
    broken = flights.copy()
    broken["CRS_DEP_TIME"] = broken["CRS_DEP_TIME"].astype(object)
    broken.loc[0, "FL_DATE"] = "2022/01/01"
    broken.loc[1, "CRS_DEP_TIME"] = 1275
    broken.loc[2, "CRS_DEP_TIME"] = "abc"
    problems = date_time_problems(broken)
    assert problems.index.tolist() == [0, 1, 2]
    assert "FL_DATE not YYYY-MM-DD" in problems.loc[0, "PROBLEM"]
    assert problems.loc[1, "PROBLEM"] == "CRS_DEP_TIME minutes >= 60"
    assert problems.loc[2, "PROBLEM"] == "CRS_DEP_TIME missing or not a number"


def test_date_time_problems_checks_arrival_time_when_present(flights):
    broken = flights.assign(CRS_ARR_TIME=[1200, 2500, 1300])
    problems = date_time_problems(broken)
    assert problems.index.tolist() == [1]
    assert problems.loc[1, "PROBLEM"] == "CRS_ARR_TIME outside 0-2400"


def test_date_format_counts(flights):
    mixed = pd.concat([flights, to_bts_dates(flights)])["FL_DATE"].tolist()
    counts = date_format_counts(mixed + ["not a date"])
    assert list(counts.values()) == [3, 3, 1]


def test_main_stops_and_lists_malformed_rows(flights, tmp_path, monkeypatch):
    broken = flights.copy()
    broken.loc[1, "CRS_DEP_TIME"] = 1275
    input_path = tmp_path / "flights_clean.parquet"
    output_path = tmp_path / "features.parquet"
    broken.to_parquet(input_path, index=False)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(input_path), str(output_path)]
    )

    with pytest.raises(SystemExit, match="Stopped"):
        build_features.main()

    assert not output_path.exists()
    problems = pd.read_csv(tmp_path / "date_time_problems.csv")
    assert problems["row"].tolist() == [1]
