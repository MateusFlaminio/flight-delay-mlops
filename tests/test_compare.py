"""src/models/compare.py: champion vs challenger with the refit-aware rule (D6)."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from src.models import compare as cmp
from src.models.registry import PRODUCTION_ALIAS
from src.models.train import INPUT_COLUMNS, LABELS, TEST_WINDOW_ARTIFACT

NAME = "compare_test_model"


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """A fresh MLflow database for each test, deleted afterwards."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_MODEL_NAME", NAME)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield MlflowClient()
    mlflow.set_tracking_uri(None)


def flights(months=("2023-10", "2023-11", "2023-12"), per_month=60, carriers=("AA",)):
    """Test-window rows: API fields + y_true cycling through the 3 classes."""
    rows = []
    for month in months:
        for i in range(per_month):
            rows.append(
                {
                    "DAY_OF_WEEK": 1 + i % 7,
                    "FL_DATE": pd.Timestamp(f"{month}-{1 + i % 28:02d}"),
                    "OP_UNIQUE_CARRIER": carriers[(i // 3) % len(carriers)],
                    "ORIGIN": "JFK",
                    "ORIGIN_CITY_NAME": "New York, NY",
                    "DEST": "LAX",
                    "DEST_CITY_NAME": "Los Angeles, CA",
                    "CRS_DEP_TIME": 800 + i,
                    "CRS_ARR_TIME": 1100 + i,
                    "DISTANCE": 2475.0,
                    "y_true": LABELS[i % 3],
                }
            )
    window = pd.DataFrame(rows)
    window["y_pred"] = window["y_true"]  # a perfect challenger unless changed
    return window


def register(client, months, window=None, model=None):
    """A registered version whose run logs `months` as final_train_months."""
    with mlflow.start_run() as run:
        mlflow.log_param("final_train_months", months)
        if window is not None:
            folder, name = TEST_WINDOW_ARTIFACT.rsplit("/", 1)
            path = Path(run.info.run_id) / name
            path.parent.mkdir()
            window.to_parquet(path, index=False)
            mlflow.log_artifact(str(path), artifact_path=folder)
        if model is None:
            X = (
                window[INPUT_COLUMNS]
                if window is not None
                else flights()[INPUT_COLUMNS]
            )
            model = DummyClassifier(strategy="constant", constant="on_time").fit(
                X, ["on_time"] * len(X)
            )
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=NAME,
            serialization_format="cloudpickle",
        )
    return str(info.registered_model_version)


def run_main(version, capsys):
    code = cmp.main(["--challenger-version", version])
    return code, capsys.readouterr().out.strip().splitlines()[-1]


def test_challenger_wins_on_months_the_champion_never_saw(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-06..2023-10")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    challenger = register(local_mlflow, "2023-09..2023-12", window=flights())

    code, reason = run_main(challenger, capsys)

    assert code == cmp.WIN
    assert reason.startswith("challenger wins")
    assert "after 2023-10" in reason
    tags = local_mlflow.get_model_version(NAME, challenger).tags
    assert tags["compare_result"] == "won"
    assert tags["compare_champion_version"] == champion
    # only November and December are new for the champion
    assert tags["compare_n_samples"] == "120"


def test_champion_is_kept_when_the_challenger_is_not_better(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-06..2023-09")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    window = flights()
    window["y_pred"] = "on_time"  # exactly what the constant champion predicts
    challenger = register(local_mlflow, "2023-09..2023-12", window=window)

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert reason.startswith("keep the champion")
    tags = local_mlflow.get_model_version(NAME, challenger).tags
    assert tags["compare_result"] == "kept_champion"


def test_no_champion_yet_means_the_challenger_wins(local_mlflow, capsys):
    challenger = register(local_mlflow, "2023-09..2023-12", window=flights())

    code, reason = run_main(challenger, capsys)

    assert code == cmp.WIN
    assert "no @production model" in reason


def test_no_new_months_for_the_champion_keeps_it(local_mlflow, capsys):
    # e.g. a retrain on the same data: the champion was refit on every test month
    champion = register(local_mlflow, "2023-09..2023-12")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    challenger = register(local_mlflow, "2023-09..2023-12", window=flights())

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert "only 0 test flights after 2023-12" in reason


def test_too_few_samples_keeps_the_champion(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-06..2023-09")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    challenger = register(
        local_mlflow, "2023-09..2023-12", window=flights(per_month=30)
    )

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert "only 90 test flights" in reason


def test_same_version_as_the_champion_keeps_it(local_mlflow, capsys):
    version = register(local_mlflow, "2023-09..2023-12", window=flights())
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, version)

    code, reason = run_main(version, capsys)

    assert code == cmp.KEEP
    assert "already @production" in reason


def test_champion_that_fails_to_load_is_an_error(local_mlflow, capsys, tmp_path):
    register(local_mlflow, "2023-06..2023-09")  # creates the registered model
    with mlflow.start_run() as run:
        mlflow.log_param("final_train_months", "2023-06..2023-09")
    broken = local_mlflow.create_model_version(
        NAME, source=(tmp_path / "missing_model").as_uri(), run_id=run.info.run_id
    )
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, broken.version)
    challenger = register(local_mlflow, "2023-09..2023-12", window=flights())

    code, reason = run_main(challenger, capsys)

    assert code == cmp.ERROR
    assert reason.startswith("comparison failed")


def test_challenger_without_a_test_window_is_an_error(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-06..2023-09")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    challenger = register(local_mlflow, "2023-09..2023-12")  # no artifact

    code, reason = run_main(challenger, capsys)

    assert code == cmp.ERROR
    assert "test_window.parquet" in reason


def test_worst_subgroup_drop_keeps_the_champion():
    """Better overall, but much worse for one airline -> keep the champion."""
    window = flights(carriers=("AA", "DL", "UA"), per_month=90)
    truth = window["y_true"].to_numpy()
    row = np.arange(len(window))
    # champion: wrong (on_time) on every 4th flight, for every airline alike
    champion_pred = np.where(row % 4 == 0, "on_time", truth)
    # challenger: perfect for AA and DL, wrong on every 2nd UA flight
    is_ua = (window["OP_UNIQUE_CARRIER"] == "UA").to_numpy()
    window["y_pred"] = np.where(is_ua & (row % 2 == 0), "on_time", truth)
    end = 2023 * 12 + 8  # champion trained up to 2023-09

    decision = cmp.decide(window, lambda X: champion_pred[X.index], end)
    assert decision.code == cmp.KEEP
    assert "worst airline" in decision.reason

    without_guard = cmp.decide(
        window, lambda X: champion_pred[X.index], end, max_subgroup_drop=None
    )
    assert without_guard.code == cmp.WIN


def test_newest_trained_month_reads_any_month_param():
    assert cmp.newest_trained_month({"final_train_months": "2023-09..2023-12"}) == (
        2023 * 12 + 11
    )
    # older runs: train_months + test_months (refit on all of them)
    old = {"train_months": "2022-01..2023-11", "test_months": "2023-12"}
    assert cmp.newest_trained_month(old) == 2023 * 12 + 11
    assert cmp.newest_trained_month({}) is None
