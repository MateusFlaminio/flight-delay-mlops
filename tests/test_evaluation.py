"""
Test for historic metric calculation (src/monitoring/evaluation.py)
"""

import math

import mlflow
import pytest

from src.monitoring.evaluation import (
    LABELS,
    MONITORING_EXPERIMENT_NAME,
    compute_round_metrics,
    log_round_metrics,
)

ON, MOD, SEV = "on_time", "moderate_delay", "severe_delay"


@pytest.fixture
def local_mlflow(monkeypatch, tmp_path):
    """
    fresh MLflow database for each test, deleted after
    """
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path} /mlflow.db")
    yield
    mlflow.set_tracking_uri(None)  # reset to default


def test_perfect_predictions(local_mlflow):
    y = [ON, MOD, SEV, ON, MOD]
    metrics = compute_round_metrics(y, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_known_mixed_case():
    # on_time F1 = 2/3, moderate F1 = 1/2, severe F1 = 2/3 -> macro = 11/18
    metrics = compute_round_metrics(
        [ON, ON, MOD, MOD, SEV],
        [ON, MOD, MOD, SEV, SEV],
    )
    assert math.isclose(metrics["f1_macro"], 11 / 18)
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_absent_class_not_counted_in_macro():
    m = compute_round_metrics([ON, ON, MOD], [ON, ON, MOD])
    assert m["f1_macro"] == 1.0
    assert math.isnan(m["f1_severe_delay"])
    assert m["n_severe_delay"] == 0


def test_predicting_absent_class_scores_zero():
    m = compute_round_metrics([ON, ON, MOD], [ON, SEV, MOD])
    assert m["f1_severe_delay"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_round_metrics([ON, MOD], [ON])


def test_log_round_metrics_creates_run(local_mlflow):
    m = compute_round_metrics([ON, ON, MOD], [ON, ON, MOD])
    run_id = log_round_metrics(m, round_id="1", model_version="3")

    run = mlflow.get_run(run_id)
    assert run.data.tags["round_id"] == "1"
    assert run.data.tags["model_version"] == "3"
    assert run.data.metrics["f1_macro"] == 1.0
    assert "f1_severe_delay" not in run.data.metrics  # NaN is skipped
    exp = mlflow.get_experiment(run.info.experiment_id)
    assert exp.name == MONITORING_EXPERIMENT_NAME
    assert LABELS == [ON, MOD, SEV]
