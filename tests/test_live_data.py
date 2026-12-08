"""Tests for the live training rows (src/data/live_data.py): never sandbox."""

import pandas as pd
import pytest

from src.data.live_data import (
    SOURCE_COLUMN,
    combine_flights,
    live_data_version,
    live_files,
    load_live_flights,
)
from src.data.preprocess import MODERATE, ON_TIME, SEVERE, TARGET_COLUMN
from src.models.train import INPUT_COLUMNS


def flight(day, carrier="AA", dep=900):
    return {
        "DAY_OF_WEEK": 1,
        "FL_DATE": f"2024-01-{day:02d}",
        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": "JFK",
        "ORIGIN_CITY_NAME": "New York, NY",
        "DEST": "LAX",
        "DEST_CITY_NAME": "Los Angeles, CA",
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": 1200,
        "DISTANCE": 2475.0,
    }


def write_joined(directory, requests):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(requests).to_parquet(directory / "joined_20240201T000000.parquet")
    return directory


@pytest.fixture
def joined(tmp_path):
    return write_joined(
        tmp_path / "joined",
        [
            {
                "request_id": "r1",
                "mode": "live",
                "instances": [flight(1), flight(2, "DL")],
                "labels": ["on_time", "severe_delay"],
            },
            {
                "request_id": "r2",
                "mode": "sandbox",
                "instances": [flight(3, "UA")],
                "labels": ["moderate_delay"],
            },
            {
                "request_id": "r3",
                "mode": None,  # legacy rows without a mode are live
                "instances": [flight(4, "UA")],
                "labels": ["moderate_delay"],
            },
        ],
    )


def test_loads_one_row_per_live_flight_and_drops_sandbox(joined):
    live = load_live_flights(INPUT_COLUMNS, joined)
    assert len(live) == 3
    assert list(live["OP_UNIQUE_CARRIER"]) == ["AA", "DL", "UA"]
    assert list(live[TARGET_COLUMN]) == [ON_TIME, SEVERE, MODERATE]
    assert (live[SOURCE_COLUMN] == "live").all()
    assert pd.Timestamp("2024-01-03") not in set(live["FL_DATE"])  # sandbox flight


def test_refuses_a_sandbox_directory(tmp_path):
    sandbox = write_joined(
        tmp_path / "data" / "sandbox",
        [
            {
                "request_id": "r",
                "mode": "sandbox",
                "instances": [flight(1)],
                "labels": ["on_time"],
            }
        ],
    )
    with pytest.raises(ValueError, match="sandbox"):
        live_files(sandbox)


def test_no_live_data_gives_an_empty_frame(tmp_path):
    live = load_live_flights(INPUT_COLUMNS, tmp_path / "missing")
    assert live.empty
    assert live_data_version([]) == "none"


def test_version_changes_with_the_content(joined):
    files = live_files(joined)
    before = live_data_version(files)
    write_joined(
        joined,
        [
            {
                "request_id": "x",
                "mode": "live",
                "instances": [flight(9)],
                "labels": ["on_time"],
            }
        ],
    )
    assert live_data_version(live_files(joined)) != before


def test_combine_keeps_each_flight_once_and_prefers_bts(joined):
    live = load_live_flights(INPUT_COLUMNS, joined)
    bts = pd.DataFrame([flight(1)]).assign(**{TARGET_COLUMN: SEVERE})
    combined = combine_flights(bts, live)
    assert len(combined) == 3
    first = combined[combined["FL_DATE"] == pd.Timestamp("2024-01-01")]
    assert list(first[SOURCE_COLUMN]) == ["bts"]
    assert list(first[TARGET_COLUMN]) == [SEVERE]


def test_training_uses_live_rows_and_logs_the_sources(
    joined, tmp_path, monkeypatch, capsys
):
    import mlflow

    from src.models.train import train

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    bts = pd.DataFrame(
        [
            {
                **flight(1 + i % 28, ["AA", "DL", "UA"][i % 3], 600 + (i % 15) * 100),
                "FL_DATE": f"{month}/{1 + i % 28}/2023 12:00:00 AM",
                TARGET_COLUMN: [1, 1, 2, 3][i % 4],
            }
            for month in (10, 11, 12)
            for i in range(30)
        ]
    )
    data_path = tmp_path / "flights_clean.parquet"
    bts.to_parquet(data_path)

    train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        test_months=1,
        min_test_rows=0,
        gate=None,
        live_dir=joined,
    )
    run = mlflow.search_runs(output_format="list")[0]
    # The 3 live flights (Jan 2024) are the newest month, so they are the test set
    assert run.data.params["n_train_bts"] == "90"
    assert run.data.params["n_test"] == "3"
    assert run.data.params["n_live_files"] == "1"
    assert run.data.tags["live_data_md5"] == live_data_version(live_files(joined))
    # The registered model was refit with the live flights among its newest rows
    assert run.data.params["n_final_train_live"] == "3"
    # ...and says so in the line workflow 5 puts in its job summary
    assert "live rows in the registered model: 3" in capsys.readouterr().out


def test_a_tiny_live_test_month_grows_the_test_window(joined, tmp_path, monkeypatch):
    """3 live flights are too few for the gate: December joins the test window."""
    import mlflow

    from src.models.train import train

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    bts = pd.DataFrame(
        [
            {
                **flight(1 + i % 28, ["AA", "DL", "UA"][i % 3], 600 + (i % 15) * 100),
                "FL_DATE": f"{month}/{1 + i % 28}/2023 12:00:00 AM",
                TARGET_COLUMN: [1, 1, 2, 3][i % 4],
            }
            for month in (10, 11, 12)
            for i in range(30)
        ]
    )
    data_path = tmp_path / "flights_clean.parquet"
    bts.to_parquet(data_path)

    train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        test_months=1,
        min_test_rows=20,
        gate=None,
        live_dir=joined,
    )
    run = mlflow.search_runs(output_format="list")[0]
    assert run.data.params["test_months"] == "2023-12..2024-01"
    assert run.data.params["n_test"] == "33"
    assert run.data.params["n_test_months"] == "2"


def test_combine_keeps_lean_category_columns(joined):
    """Live rows with codes BTS has never seen don't turn categories into text."""
    live = load_live_flights(INPUT_COLUMNS, joined)
    bts = pd.DataFrame([flight(10, "B6")]).assign(**{TARGET_COLUMN: ON_TIME})
    for column in ("OP_UNIQUE_CARRIER", "ORIGIN", "DEST"):
        bts[column] = bts[column].astype("category")
    combined = combine_flights(bts, live)
    assert isinstance(combined["OP_UNIQUE_CARRIER"].dtype, pd.CategoricalDtype)
    assert set(combined["OP_UNIQUE_CARRIER"]) == {"B6", "AA", "DL", "UA"}
    assert isinstance(combined[SOURCE_COLUMN].dtype, pd.CategoricalDtype)
    assert list(combined[SOURCE_COLUMN]) == ["bts", "live", "live", "live"]
