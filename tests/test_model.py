"""Tests for training and the model registry.

They use a temporary local MLflow database, so they run anywhere (including CI)
without needing the MLflow server on VM1.
"""

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import app
from serving.schemas import FlightRecord
from src.data.preprocess import TARGET_COLUMN
from src.models.registry import (
    current_production_version,
    production_model_uri,
    set_staging,
)
from src.models.train import (
    CLASS_NAMES,
    INPUT_COLUMNS,
    QualityGateError,
    check_quality_gate,
    evaluate,
    train,
)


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
        test_months=1,
        gate=None,
    )
    assert current_production_version("test_model").version == int(version)

    # Do exactly what the API will do: load the production model and predict raw flights
    model = mlflow.pyfunc.load_model(production_model_uri("test_model"))
    rows = pd.read_parquet(data_path)[INPUT_COLUMNS].head(3)
    assert set(model.predict(rows)) <= set(CLASS_NAMES.values())


def test_stage_does_not_touch_production(data_path, local_mlflow):
    version = train(
        data_path=data_path,
        model_name="test_model",
        stage=True,
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )
    client = mlflow.MlflowClient()

    staging = client.get_model_version_by_alias("test_model", "staging")
    assert staging.version == int(version)
    assert current_production_version("test_model") is None


def test_set_staging_moves_alias(data_path, local_mlflow):
    first = train(
        data_path=data_path,
        model_name="m",
        stage=True,
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )
    second = train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )

    set_staging("m", second)

    client = mlflow.MlflowClient()
    assert client.get_model_version_by_alias("m", "staging").version == int(second)
    assert first != second


def test_evaluate_logs_every_class():
    y_true = ["on_time", "moderate_delay", "severe_delay", "on_time"]
    y_pred = ["on_time", "moderate_delay", "on_time", "on_time"]

    metrics = evaluate(y_true, y_pred)
    assert metrics["test_recall_severe_delay"] == 0
    assert metrics["test_pred_share_on_time"] == 0.75
    for label in CLASS_NAMES.values():
        assert f"test_f1_{label}" in metrics


def test_quality_gate_rejects_model_that_never_predicts_a_class():
    y_true = ["on_time"] * 8 + ["moderate_delay", "severe_delay"]
    problems = check_quality_gate(evaluate(y_true, ["on_time"] * 10))
    assert any("moderate_delay" in p for p in problems)
    assert any("severe_delay" in p for p in problems)


def test_failed_gate_registers_nothing(data_path, local_mlflow):
    with pytest.raises(QualityGateError):
        train(
            data_path=data_path,
            model_name="test_model",
            promote=True,
            params={"max_iter": 5},
            test_months=1,
            gate={"min_f1_macro": 1.01, "min_pred_share": 0.0},
        )
    client = mlflow.MlflowClient()
    assert client.search_model_versions("name='test_model'") == []
    exp = client.get_experiment_by_name("flight-delay-baseline")
    assert (
        client.search_runs(exp.experiment_id)[0].data.tags["quality_gate"] == "failed"
    )


def test_api_serves_the_production_model_from_mlflow(
    data_path, local_mlflow, monkeypatch
):
    version = train(
        data_path=data_path,
        model_name="test_model",
        promote=True,
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow.get_tracking_uri())
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "test_model")
    monkeypatch.delenv("MODEL_ALIAS", raising=False)

    rows = pd.read_parquet(data_path)[INPUT_COLUMNS].head(5)
    rows["FL_DATE"] = pd.to_datetime(
        rows["FL_DATE"], format="%m/%d/%Y %I:%M:%S %p"
    ).dt.strftime("%Y-%m-%d")

    with TestClient(app) as client:  # "with" runs startup, which loads the model
        health = client.get("/health")
        response = client.post(
            "/classify",
            json={
                "request_id": "production-model-request",
                "instances": rows.to_dict(orient="records"),
            },
        )
    app.state.model = None

    assert health.status_code == 200
    assert health.json()["model_version"] == version
    assert response.status_code == 200
    labels = response.json()["classifications"]
    assert len(labels) == 5
    assert set(labels) <= set(CLASS_NAMES.values())


def test_run_logs_data_provenance(data_path, local_mlflow):
    train(
        data_path=data_path,
        model_name="test_model",
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )
    client = mlflow.MlflowClient()
    run = client.search_runs(
        client.get_experiment_by_name("flight-delay-baseline").experiment_id
    )[0]
    assert run.data.params["sample_frac"] == "1.0"
    assert run.data.params["train_months"] == "2022-01..2022-02"
    assert run.data.params["test_months"] == "2022-03..2022-03"
    assert "data_md5" in run.data.tags


def test_registered_model_is_refit_on_all_months(data_path, local_mlflow):
    version = train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        test_months=1,
        gate=None,
    )
    run = mlflow.search_runs(output_format="list")[0]
    assert run.data.params["refit_all_data"] == "True"
    assert run.data.params["final_train_months"] == "2022-01..2022-03"
    assert run.data.params["n_final_train"] == "90"
    # Test metrics still come from the model that did not see the test month
    assert run.data.params["n_test"] == "30"
    model = mlflow.sklearn.load_model(f"models:/m/{version}")
    history = model.named_steps["features"].named_transformers["history"]
    assert history.last_month_ == 2022 * 12 + 2  # March 2022: the test month


def test_no_refit_registers_the_tested_model(data_path, local_mlflow):
    version = train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        test_months=1,
        gate=None,
        refit_all=False,
    )
    model = mlflow.sklearn.load_model(f"models:/m/{version}")
    history = model.named_steps["features"].named_transformers["history"]
    assert history.last_month_ == 2022 * 12 + 1  # February: test month left out


def test_test_months_hold_out_the_newest_months(data_path, local_mlflow):
    # 4 months, so 2 months are left for training (a single training month has
    # no earlier delay history at all)
    flights = pd.read_parquet(data_path)
    april = flights.assign(FL_DATE=flights["FL_DATE"].str.replace("3/", "4/", n=1))
    flights = flights[flights["FL_DATE"].str.startswith(("1/", "2/", "3/"))]
    pd.concat([flights, april[april["FL_DATE"].str.startswith("4/")]]).to_parquet(
        data_path
    )
    train(
        data_path=data_path,
        model_name="m",
        params={"max_iter": 5},
        gate=None,
        test_months=2,
    )
    run = mlflow.search_runs(output_format="list")[0]
    assert run.data.params["train_months"] == "2022-01..2022-02"
    assert run.data.params["test_months"] == "2022-03..2022-04"
    assert run.data.params["n_test_months"] == "2"


def test_load_training_params(tmp_path):
    from src.models.train import TRAINING_DEFAULTS, load_training_params

    assert load_training_params(tmp_path / "missing.yaml") == TRAINING_DEFAULTS
    path = tmp_path / "params.yaml"
    path.write_text("training:\n  test_months: 2\n")
    assert load_training_params(path)["test_months"] == 2
    path.write_text("training:\n  holdout: 2\n")
    with pytest.raises(ValueError):
        load_training_params(path)
