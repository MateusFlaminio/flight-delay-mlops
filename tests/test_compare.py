"""src/models/compare.py: champion vs challenger with the refit-aware rule."""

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


def register(client, months, window=None, model=None, test_months=None):
    """A registered version whose run logs `months` as final_train_months."""
    with mlflow.start_run() as run:
        mlflow.log_param("final_train_months", months)
        if test_months:
            mlflow.log_param("test_months", test_months)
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


# The fixtures are small, so the MLflow tests lower the sample minimums;
# the defaults have their own tests below.
SMALL = ["--min-samples", "100", "--min-subgroup-samples", "30"]


def run_main(version, capsys, args=SMALL):
    code = cmp.main(["--challenger-version", version, *args])
    return code, capsys.readouterr().out.strip().splitlines()[-1]


def unseen_end():
    """A champion trained up to 2023-09: every month of flights() is new to it."""
    return 2023 * 12 + 8


def with_wrong(truth, wrong):
    """`truth` with the rows in the boolean mask `wrong` shifted to another class."""
    shifted = np.array([LABELS[(LABELS.index(t) + 1) % 3] for t in truth])
    return np.where(wrong, shifted, truth)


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


def test_champion_is_kept_when_the_challenger_is_worse(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-06..2023-09")
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    window = flights()
    # every prediction wrong: macro-F1 0, below the constant champion's
    window["y_pred"] = with_wrong(window["y_true"].to_numpy(), True)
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

    small = {"min_samples": 100, "min_subgroup_samples": 30}

    decision = cmp.decide(window, lambda X: champion_pred[X.index], end, **small)
    assert decision.code == cmp.KEEP
    assert "worst airline" in decision.reason

    without_guard = cmp.decide(
        window,
        lambda X: champion_pred[X.index],
        end,
        max_subgroup_drop=None,
        **small,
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


def test_slightly_worse_challenger_still_wins_by_default():
    """Non-inferiority: the pre-refit challenger may be up to 0.01 worse."""
    window = flights(per_month=1000)
    truth = window["y_true"].to_numpy()
    row = np.arange(len(window))
    perfect = lambda X: truth[X.index]

    window["y_pred"] = with_wrong(truth, row % 200 == 0)  # ~0.005 worse
    decision = cmp.decide(window, perfect, unseen_end())
    assert decision.code == cmp.WIN, decision.reason

    window["y_pred"] = with_wrong(truth, row % 20 == 0)  # ~0.05 worse
    decision = cmp.decide(window, perfect, unseen_end())
    assert decision.code == cmp.KEEP
    assert "margin -0.01" in decision.reason

    # the old superiority rule would have kept the champion
    window["y_pred"] = with_wrong(truth, row % 200 == 0)
    strict = cmp.decide(window, perfect, unseen_end(), margin=0.01)
    assert strict.code == cmp.KEEP


def test_default_minimum_is_2000_flights():
    window = flights(per_month=600)  # 1800 flights
    decision = cmp.decide(window, lambda X: np.full(len(X), "on_time"), unseen_end())
    assert decision.code == cmp.KEEP
    assert "only 1800 test flights" in decision.reason
    assert "need 2000" in decision.reason


def test_small_subgroups_are_ignored_by_the_subgroup_check():
    """A bad score on an airline with < 200 flights is noise, not a veto."""
    window = flights(per_month=1000)
    window.loc[:149, "OP_UNIQUE_CARRIER"] = "UA"  # 150 UA flights, the rest AA
    truth = window["y_true"].to_numpy()
    row = np.arange(len(window))
    window["y_pred"] = with_wrong(truth, (row < 150) & (row % 10 == 0))
    perfect = lambda X: truth[X.index]

    assert cmp.decide(window, perfect, unseen_end()).code == cmp.WIN
    vetoed = cmp.decide(window, perfect, unseen_end(), min_subgroup_samples=100)
    assert vetoed.code == cmp.KEEP
    assert "worst airline" in vetoed.reason


LEGACY_MODULE = '''
import numpy as np


class LegacyChampion:
    """Stands for a model class that only exists in an older version of `src`."""

    def predict(self, X):
        return np.array(["on_time"] * len(X))
'''

LEGACY_LOGGER = """
import sys

import mlflow

legacy_root, tracking_uri, name = sys.argv[1:]
sys.path.insert(0, legacy_root)
from src.legacy_champion import LegacyChampion

mlflow.set_tracking_uri(tracking_uri)
with mlflow.start_run():
    mlflow.log_param("final_train_months", "2022-01..2022-06")
    info = mlflow.sklearn.log_model(
        LegacyChampion(),
        name="model",
        registered_model_name=name,
        code_paths=[legacy_root + "/src"],
        serialization_format="cloudpickle",
    )
print(info.registered_model_version)
"""


def test_champion_trained_with_older_code_is_scored_with_its_own_code(
    local_mlflow, tmp_path, capsys
):
    """Regression: v5 (older FlightFeatures) failed with "'FlightFeatures' object
    has no attribute 'encoder_'" because the comparison loaded it next to today's
    `src`. The champion must run with the `src` saved in its own code_paths."""
    import subprocess
    import sys

    legacy_root = tmp_path / "legacy"
    (legacy_root / "src").mkdir(parents=True)
    (legacy_root / "src/__init__.py").write_text("")
    (legacy_root / "src/legacy_champion.py").write_text(LEGACY_MODULE)
    # Logged from another process: today's `src` has no legacy_champion module
    logged = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            LEGACY_LOGGER,
            str(legacy_root),
            mlflow.get_tracking_uri(),
            NAME,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    champion = logged.stdout.strip().splitlines()[-1]
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    # Loading it here, where `src` is the repository's, fails the old way
    with pytest.raises(ModuleNotFoundError):
        mlflow.sklearn.load_model(f"models:/{NAME}/{champion}")
    challenger = register(local_mlflow, "2023-09..2023-12", window=flights())

    code, reason = run_main(challenger, capsys)

    assert code == cmp.WIN, reason
    tags = local_mlflow.get_model_version(NAME, challenger).tags
    assert tags["compare_champion_version"] == champion
    assert "compare_champion_f1_macro" in tags  # the champion was actually scored


# Rule 4: no unseen months, but both runs logged a test window on the same months
SAME = "2023-10..2023-12"


def champion_with_window(client, wrong_share):
    """@production trained on every test month, its window `wrong_share` wrong."""
    window = flights()
    wrong = np.arange(len(window)) % 100 < wrong_share * 100
    window["y_pred"] = with_wrong(window["y_true"].to_numpy(), wrong)
    champion = register(client, "2023-09..2023-12", window=window, test_months=SAME)
    client.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    return champion


def test_same_test_months_clearly_better_challenger_wins(local_mlflow, capsys):
    champion_with_window(local_mlflow, wrong_share=0.30)
    challenger = register(
        local_mlflow, "2023-09..2023-12", window=flights(), test_months=SAME
    )

    code, reason = run_main(challenger, capsys)

    assert code == cmp.WIN
    assert f"same test months {SAME}" in reason
    tags = local_mlflow.get_model_version(NAME, challenger).tags
    assert tags["compare_mode"] == "same_test_months"


def test_same_test_months_needs_a_clear_gain(local_mlflow, capsys):
    # Equal scores (e.g. a retrain on the same data) must not replace the champion
    champion_with_window(local_mlflow, wrong_share=0.0)
    challenger = register(
        local_mlflow, "2023-09..2023-12", window=flights(), test_months=SAME
    )

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert "margin +0.005" in reason


def test_different_test_months_keep_the_champion(local_mlflow, capsys):
    champion_with_window(local_mlflow, wrong_share=0.30)
    challenger = register(
        local_mlflow,
        "2023-09..2023-12",
        window=flights(),
        test_months="2023-11..2024-01",
    )

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert "test months differ" in reason


def test_champion_without_a_window_keeps_it(local_mlflow, capsys):
    champion = register(local_mlflow, "2023-09..2023-12", test_months=SAME)
    local_mlflow.set_registered_model_alias(NAME, PRODUCTION_ALIAS, champion)
    challenger = register(
        local_mlflow, "2023-09..2023-12", window=flights(), test_months=SAME
    )

    code, reason = run_main(challenger, capsys)

    assert code == cmp.KEEP
    assert "has no test window" in reason
