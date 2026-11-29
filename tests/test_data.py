"""Tests for data preprocessing and cleaning pipelines."""

import pandas as pd
import pytest

from src.data.preprocess import (
    REQUIRED_RAW_COLUMNS,
    TARGET_COLUMN,
    filter_valid_flights,
    parse_flight_dates,
    validate_raw_columns,
)


def test_validate_raw_columns_success():
    """Test that validation passes when all required columns are present."""
    df = pd.DataFrame(columns=REQUIRED_RAW_COLUMNS)
    # Should execute without raising an error
    validate_raw_columns(df)


def test_validate_raw_columns_failure():
    """Test that validation raises a ValueError when columns are missing."""
    df = pd.DataFrame(columns=["DAY_OF_WEEK", "FL_DATE"])  # Missing most columns
    with pytest.raises(ValueError, match="missing required column"):
        validate_raw_columns(df)


def test_filter_valid_flights():
    """Test that cancelled/diverted flights are filtered out and targets are mapped correctly."""
    data = {
        "DAY_OF_WEEK": [1, 2],
        "FL_DATE": ["2022-01-01", "2022-01-02"],
        "OP_UNIQUE_CARRIER": ["AA", "DL"],
        "ORIGIN": ["JFK", "LAX"],
        "ORIGIN_CITY_NAME": ["New York", "Los Angeles"],
        "DEST": ["LAX", "JFK"],
        "DEST_CITY_NAME": ["Los Angeles", "New York"],
        "CRS_DEP_TIME": [900, 1000],
        "DEP_DELAY_GROUP": [0.0, 1.0],
        "CRS_ARR_TIME": [1200, 1300],
        "ARR_DELAY_GROUP": [0.0, 4.0],  # 0 -> ON_TIME (1), 4 -> SEVERE (3)
        "CANCELLED": [0.0, 1.0],  # Second row is cancelled (should be dropped)
        "DIVERTED": [0.0, 0.0],
        "DISTANCE": [2400.0, 2450.0],
    }

    df = pd.DataFrame(data)
    cleaned_df = filter_valid_flights(df)

    # Only the first row should be kept (second is cancelled)
    assert len(cleaned_df) == 1
    assert TARGET_COLUMN in cleaned_df.columns
    # Check that ARR_DELAY_GROUP 0 mapped to ON_TIME (1)
    assert cleaned_df.iloc[0][TARGET_COLUMN] == 1


def raw_flight(**overrides):
    """One raw BTS flight, as read from a new labels round."""
    data = {
        "DAY_OF_WEEK": [1],
        "FL_DATE": ["2022-01-01"],
        "OP_UNIQUE_CARRIER": [" aa "],
        "ORIGIN": [" jfk"],
        "ORIGIN_CITY_NAME": ["New York, NY"],
        "DEST": ["XYZ"],
        "DEST_CITY_NAME": ["New Airport, TX"],
        "CRS_DEP_TIME": [900],
        "DEP_DELAY_GROUP": [0.0],
        "CRS_ARR_TIME": [1200],
        "ARR_DELAY_GROUP": [0.0],
        "CANCELLED": [0.0],
        "DIVERTED": [0.0],
        "DISTANCE": [100.0],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_filter_valid_flights_normalizes_categorical_codes():
    """Casing/whitespace must not create a second 'new' category downstream."""
    cleaned = filter_valid_flights(raw_flight())
    assert cleaned.loc[0, "OP_UNIQUE_CARRIER"] == "AA"
    assert cleaned.loc[0, "ORIGIN"] == "JFK"


def test_filter_valid_flights_keeps_unseen_airport():
    """A brand-new airport is data, not an error: the feature fallback handles it."""
    cleaned = filter_valid_flights(raw_flight())
    assert cleaned.loc[0, "DEST"] == "XYZ"


def test_filter_valid_flights_keeps_missing_codes_missing():
    cleaned = filter_valid_flights(raw_flight(ORIGIN=[None]))
    assert pd.isna(cleaned.loc[0, "ORIGIN"])


def test_parse_flight_dates_iso_and_raw_bts_format():
    """The raw BTS export writes FL_DATE as '1/3/2022 12:00:00 AM', the API as ISO."""
    dates = parse_flight_dates(
        pd.Series(["2022-01-03", "1/3/2022 12:00:00 AM", "12/31/2022 12:00:00 AM"])
    )
    assert dates.tolist() == [
        pd.Timestamp("2022-01-03"),
        pd.Timestamp("2022-01-03"),
        pd.Timestamp("2022-12-31"),
    ]


def test_parse_flight_dates_accepts_datetimes_and_keeps_index():
    values = pd.Series(pd.to_datetime(["2022-05-01 10:30"]), index=[7])
    dates = parse_flight_dates(values)
    assert dates.index.tolist() == [7]
    assert dates.iloc[0] == pd.Timestamp("2022-05-01")  # time dropped


@pytest.mark.parametrize("bad", ["not a date", "2022-13-01", "31/12/2022", None])
def test_parse_flight_dates_rejects_invalid(bad):
    with pytest.raises(ValueError, match="invalid date"):
        parse_flight_dates(pd.Series(["2022-01-01", bad]))
