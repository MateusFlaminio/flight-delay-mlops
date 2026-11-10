"""Tests for training and the model registry.

They use a temporary local MLflow database, so they run anywhere (including CI)
without needing the MLflow server on VM1.
"""

import mlflow
import pandas as pd
import pytest

from serving.schemas import FlightRecord
from src.data.preprocess import TARGET_COLUMN
from src.models.registry import (
    current_production_version,
    production_model_uri,
    set_staging,
)
from src.models.train import CLASS_NAMES, INPUT_COLUMNS, train


@pytest.fixture
def data_path(tmp_path):
    """A tiny fake dataset: 3 months with 30 flights each, covering all 3 classes."""
    rows = [
        {
            "DAY_OF_WEEK": 1 + i % 7,
            "FL_DATE": f"{month}/{1 + i % 28}/2022 12:00:00 AM",
            "OP_UNIQUE_CARRIER": ["AA", "DL", "UA"][i % 3],
            "ORIGIN": ["JFK", "LAX"][i % 2],
            "ORIGIN_CITY_NAME": ["New York, NY", "Los Angeles, CA"][i % 2],
            "DEST": ["LAX", "JFK"][i % 2],
            "DEST_CITY_NAME": ["Los Angeles, CA", "New York, NY"][i % 2],
            "CRS_DEP_TIME": 600 + (i % 15) * 100,
            "CRS_ARR_TIME": 900 + (i % 12) * 100,
            "DISTANCE": 2475.0,
            TARGET_COLUMN: [1, 1, 2, 3][i % 4],
        }
        for month in (1, 2, 3)
        for i in range(30)
    ]
    path = tmp_path / "flights_clean.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """A fresh MLflow database for each test, deleted afterwards."""
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    mlflow.set_tracking_uri(None)


def test_model_inputs_match_api_schema():
    # If someone changes the API fields, the model inputs have to change too
    assert set(INPUT_COLUMNS) == set(FlightRecord.model_fields)


def test_train_register_promote_and_load(data_path, local_mlflow):
    version = train(
        data_path=data_path,
        model_name="test_model",
        promote=True,
        params={"max_iter": 5},
    )
    assert current_production_version("test_model").version == int(version)

    # Do exactly what the API will do: load the production model and predict raw flights
    model = mlflow.pyfunc.load_model(production_model_uri("test_model"))
    rows = pd.read_parquet(data_path)[INPUT_COLUMNS].head(3)
    assert set(model.predict(rows)) <= set(CLASS_NAMES.values())


def test_stage_does_not_touch_production(data_path, local_mlflow):
    version = train(
        data_path=data_path, model_name="test_model", stage=True, params={"max_iter": 5}
    )
    client = mlflow.MlflowClient()

    staging = client.get_model_version_by_alias("test_model", "staging")
    assert staging.version == int(version)
    assert current_production_version("test_model") is None


def test_set_staging_moves_alias(data_path, local_mlflow):
    first = train(
        data_path=data_path, model_name="m", stage=True, params={"max_iter": 5}
    )
    second = train(data_path=data_path, model_name="m", params={"max_iter": 5})

    set_staging("m", second)

    client = mlflow.MlflowClient()
    assert client.get_model_version_by_alias("m", "staging").version == int(second)
    assert first != second
