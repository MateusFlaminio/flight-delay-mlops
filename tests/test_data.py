"""Tests for data preprocessing and cleaning pipelines."""

import pandas as pd
import pytest

from src.data.preprocess import (
    REQUIRED_RAW_COLUMNS,
    TARGET_COLUMN,
    filter_valid_flights,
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


def test_all_delay_class_mappings():
    """Test that early, on-time, moderate, and severe delays map to the correct classes."""
    data = {
        "DAY_OF_WEEK": [1, 1, 1, 1, 1],
        "FL_DATE": ["2022-01-01"] * 5,
        "OP_UNIQUE_CARRIER": ["AA"] * 5,
        "ORIGIN": ["JFK"] * 5,
        "ORIGIN_CITY_NAME": ["New York"] * 5,
        "DEST": ["LAX"] * 5,
        "DEST_CITY_NAME": ["Los Angeles"] * 5,
        "CRS_DEP_TIME": [900] * 5,
        "DEP_DELAY_GROUP": [0.0] * 5,
        "CRS_ARR_TIME": [1200] * 5,
        "CANCELLED": [0, 0, 0, 0, 0],
        "DIVERTED": [0, 0, 0, 0, 0],
        "DISTANCE": [2400.0] * 5,
        # -2 (Early), 0 (On time), 2 (Moderate), 4 (Severe), 12 (Max Severe)
        "ARR_DELAY_GROUP": [-2.0, 0.0, 2.0, 4.0, 12.0],
    }

    df = pd.DataFrame(data)
    cleaned_df = filter_valid_flights(df)

    # Check mappings match DELAY_CLASS_BY_GROUP from preprocess.py
    targets = cleaned_df[TARGET_COLUMN].tolist()
    assert targets == [1, 1, 2, 3, 3]  # ON_TIME, ON_TIME, MODERATE, SEVERE, SEVERE


def test_diverted_and_missing_labels_are_dropped():
    """Test that diverted flights and records missing a target label are removed."""
    data = {
        "DAY_OF_WEEK": [1, 2, 3],
        "FL_DATE": ["2022-01-01", "2022-01-02", "2022-01-03"],
        "OP_UNIQUE_CARRIER": ["AA", "DL", "WN"],
        "ORIGIN": ["JFK", "LAX", "ORD"],
        "ORIGIN_CITY_NAME": ["New York", "Los Angeles", "Chicago"],
        "DEST": ["LAX", "JFK", "ATL"],
        "DEST_CITY_NAME": ["Los Angeles", "New York", "Atlanta"],
        "CRS_DEP_TIME": [900, 1000, 1100],
        "DEP_DELAY_GROUP": [0.0, 1.0, -1.0],
        "CRS_ARR_TIME": [1200, 1300, 1400],
        "DISTANCE": [2400.0, 2450.0, 600.0],
        "CANCELLED": [0, 0, 0],
        # Row 1 is diverted. Row 2 is valid. Row 3 has a missing delay group.
        "DIVERTED": [1, 0, 0],
        "ARR_DELAY_GROUP": [0.0, 1.0, None],
    }

    df = pd.DataFrame(data)
    cleaned_df = filter_valid_flights(df)

    # Only the second flight (DL) should remain
    assert len(cleaned_df) == 1
    assert cleaned_df.iloc[0]["OP_UNIQUE_CARRIER"] == "DL"


def test_unknown_delay_group_is_dropped():
    """Test that an unexpectedly high delay group not in the mapping dictionary is dropped."""
    df = pd.DataFrame(
        {
            "DAY_OF_WEEK": [1],
            "FL_DATE": ["2025-05-15"],
            "OP_UNIQUE_CARRIER": ["WN"],
            "ORIGIN": ["ATL"],
            "ORIGIN_CITY_NAME": ["Atlanta"],
            "DEST": ["ORD"],
            "DEST_CITY_NAME": ["Chicago"],
            "CRS_DEP_TIME": [1200],
            "DEP_DELAY_GROUP": [0.0],
            "CRS_ARR_TIME": [1400],
            "CANCELLED": [0],
            "DIVERTED": [0],
            "DISTANCE": [600.0],
            "ARR_DELAY_GROUP": [15.0],  # 15 is not in DELAY_CLASS_BY_GROUP
        }
    )

    cleaned_df = filter_valid_flights(df)

    # The row should be dropped because the unmapped value becomes NaN
    assert len(cleaned_df) == 0
