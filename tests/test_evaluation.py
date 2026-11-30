"""Tests for historic metric calculation (src/monitoring/evaluation.py)."""

import json
import math

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.monitoring.evaluation import (
    LABELS,
    MONITORING_EXPERIMENT_NAME,
    _json_safe,
    _read_labels_file,
    compute_round_metrics,
    compute_subgroup_metrics,
    evaluate_joined_round,
    evaluate_round,
    join_predictions_with_ground_truth,
    load_request_logs,
    log_round_metrics,
)

ON, MOD, SEV = "on_time", "moderate_delay", "severe_delay"


@pytest.fixture
def local_mlflow(monkeypatch, tmp_path):
    """Fresh MLflow database for each test, deleted afterwards."""
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    yield
    mlflow.set_tracking_uri(None)  # reset to default


def test_perfect_predictions():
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


def flight(carrier="AA", dep=900, date="2026-01-05", **extra):
    return {
        "FL_DATE": date,
        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "CRS_DEP_TIME": dep,
        **extra,
    }


def logged(prediction, received_at="2026-01-05T10:00:00Z", model_version=3, **kw):
    return flight(
        **kw,
        request_id="r1",
        row_index=0,
        received_at=received_at,
        model_version=model_version,
        prediction=prediction,
    )


def test_load_request_logs_reads_all_days_and_keeps_times_as_ints(tmp_path):
    for day in ("2026-01-05", "2026-01-06"):
        pd.DataFrame([logged(ON)]).to_json(
            tmp_path / f"requests-{day}.jsonl", orient="records", lines=True
        )
    logs = load_request_logs(tmp_path)
    assert len(logs) == 2
    assert logs["CRS_DEP_TIME"].tolist() == [900, 900]


def test_load_request_logs_filters_out_sandbox_by_default(tmp_path):
    rows = [
        logged(ON, carrier="AA", mode="live"),
        logged(SEV, carrier="DL", mode="sandbox"),
        logged(MOD, carrier="UA"),  # legacy row without mode
    ]
    with (tmp_path / "requests-2026-01-05.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    live_logs = load_request_logs(tmp_path)
    assert live_logs["OP_UNIQUE_CARRIER"].tolist() == ["AA", "UA"]

    all_logs = load_request_logs(tmp_path, live_only=False)
    assert all_logs["OP_UNIQUE_CARRIER"].tolist() == ["AA", "DL", "UA"]


def test_join_excludes_sandbox_predictions():
    preds = pd.DataFrame(
        [
            logged(ON, carrier="AA", mode="live"),
            logged(SEV, carrier="DL", mode="sandbox"),
        ]
    )
    truth = pd.DataFrame(
        [
            flight(carrier="AA", ARR_DELAY_CLASS=1),
            flight(carrier="DL", ARR_DELAY_CLASS=3),
        ]
    )
    joined = join_predictions_with_ground_truth(preds, truth, round_id="1")
    assert joined["OP_UNIQUE_CARRIER"].tolist() == ["AA"]


def test_join_normalizes_dates_and_label_codes():
    preds = pd.DataFrame([logged(ON, carrier="AA"), logged(SEV, carrier="DL")])
    truth = pd.DataFrame(
        [
            flight(carrier="AA", date="1/5/2026 12:00:00 AM", ARR_DELAY_CLASS=1),
            flight(carrier="DL", date="1/5/2026 12:00:00 AM", ARR_DELAY_CLASS=2),
        ]
    )
    joined = join_predictions_with_ground_truth(preds, truth, round_id=1)
    assert sorted(zip(joined.OP_UNIQUE_CARRIER, joined.y_true, joined.y_pred)) == [
        ("AA", ON, ON),
        ("DL", MOD, SEV),
    ]
    assert set(joined.round_id) == {1}


def test_join_drops_rows_with_missing_or_invalid_keys():
    preds = pd.DataFrame([logged(ON, carrier="AA"), logged(ON, carrier="DL", dep=None)])
    truth = pd.DataFrame(
        [
            flight(carrier="AA", ARR_DELAY_CLASS=1),
            flight(carrier="DL", dep=None, ARR_DELAY_CLASS=1),  # NaN dep time
            flight(carrier=None, ARR_DELAY_CLASS=1),  # missing carrier, not "NONE"
            flight(carrier="UA", date="not a date", ARR_DELAY_CLASS=1),  # bad date
        ]
    )
    joined = join_predictions_with_ground_truth(preds, truth, 1)
    assert joined.OP_UNIQUE_CARRIER.tolist() == ["AA"]


def test_join_keeps_latest_prediction_for_repeated_flight():
    preds = pd.DataFrame(
        [
            logged(MOD, received_at="2026-01-05T10:00:00Z"),
            logged(ON, received_at="2026-01-05T11:00:00Z"),
        ]
    )
    truth = pd.DataFrame([flight(ARR_DELAY_CLASS=1)])
    assert join_predictions_with_ground_truth(preds, truth, 1).y_pred.tolist() == [ON]


def test_join_drops_ambiguous_labels():
    preds = pd.DataFrame([logged(ON)])
    truth = pd.DataFrame([flight(ARR_DELAY_CLASS=1), flight(ARR_DELAY_CLASS=3)])
    assert join_predictions_with_ground_truth(preds, truth, 1).empty


def test_evaluate_round_logs_one_run_per_model_version(local_mlflow):
    preds = pd.DataFrame(
        [
            logged(ON, carrier="AA", model_version=3),
            logged(ON, carrier="DL", model_version=4),
        ]
    )
    truth = pd.DataFrame(
        [flight(carrier=c, ARR_DELAY_CLASS=1) for c in ("AA", "DL", "UA")]
    )
    run_ids = evaluate_round(preds, truth, round_id="2")
    assert set(run_ids) == {"3", "4"}
    run = mlflow.get_run(run_ids["3"])
    assert run.data.tags["round_id"] == "2"
    assert run.data.metrics["label_coverage"] == pytest.approx(2 / 3)


def test_evaluate_round_writes_metrics_json_atomically(local_mlflow, tmp_path):
    preds = pd.DataFrame([logged(ON, carrier="AA", model_version=3)])
    truth = pd.DataFrame([flight(carrier="AA", ARR_DELAY_CLASS=1)])
    out = tmp_path / "out" / "metrics.json"
    run_ids = evaluate_round(preds, truth, round_id="2", metrics_path=out)

    data = json.loads(out.read_text(encoding="utf-8"))  # strict JSON (no NaN)
    assert data["round_id"] == "2"
    assert data["models"]["3"]["run_id"] == run_ids["3"]
    assert data["models"]["3"]["f1_severe_delay"] is None  # absent class -> null
    assert not out.with_name(f"{out.name}.tmp").exists()


def test_evaluate_round_writes_joined_parquet_with_features(local_mlflow, tmp_path):
    preds = pd.DataFrame([logged(ON, DISTANCE=2475)])
    truth = pd.DataFrame([flight(ARR_DELAY_CLASS=1)])
    out = tmp_path / "joined.parquet"
    evaluate_round(preds, truth, round_id="2", joined_path=out)

    df = pd.read_parquet(out)
    assert {"y_true", "y_pred", "DISTANCE"} <= set(df.columns)
    assert not out.with_name(f"{out.name}.tmp").exists()


def test_missing_and_mixed_model_versions_do_not_coerce_to_float():
    preds = pd.DataFrame(
        [
            logged(ON, carrier="AA", model_version=3),
            logged(ON, carrier="DL", model_version=None),
        ]
    )
    truth = pd.DataFrame(
        [
            flight(carrier="AA", ARR_DELAY_CLASS=1),
            flight(carrier="DL", ARR_DELAY_CLASS=1),
        ]
    )
    joined = join_predictions_with_ground_truth(preds, truth, 1)
    by_carrier = dict(zip(joined["OP_UNIQUE_CARRIER"], joined["model_version"]))
    assert by_carrier == {"AA": "3", "DL": "unknown"}


def test_read_labels_file_rejects_unsupported_extension(tmp_path):
    bad = tmp_path / "labels.jsonl"
    bad.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported labels file format"):
        _read_labels_file(bad)


def joined_rows(rows):
    """Build joined rows from (carrier, origin, y_true, y_pred) tuples."""
    return pd.DataFrame(
        rows, columns=["OP_UNIQUE_CARRIER", "ORIGIN", "y_true", "y_pred"]
    )


def by_group(records, group_type):
    return {r["group_value"]: r for r in records if r["group_type"] == group_type}


def test_subgroup_metrics_per_airline():
    joined = joined_rows(
        [
            ("AA", "JFK", ON, ON),
            ("AA", "JFK", ON, MOD),
            ("AA", "JFK", MOD, MOD),
            ("AA", "JFK", MOD, SEV),
            ("AA", "JFK", SEV, SEV),
            ("DL", "ATL", ON, ON),
            ("DL", "ATL", MOD, MOD),
        ]
    )
    airlines = by_group(compute_subgroup_metrics(joined, min_samples=1), "airline")

    aa = airlines["AA"]  # same case as test_known_mixed_case
    assert aa["n_samples"] == 5
    assert aa["f1_macro"] == pytest.approx(11 / 18)
    assert aa["accuracy"] == pytest.approx(0.6)
    assert aa["recall"] == {ON: 0.5, MOD: 0.5, SEV: 1.0}
    assert aa["recall_macro"] == pytest.approx(2 / 3)

    dl = airlines["DL"]
    assert dl["f1_macro"] == 1.0
    assert dl["recall"][ON] == 1.0
    assert math.isnan(dl["recall"][SEV])  # no severe flights in the group
    assert dl["recall_macro"] == 1.0  # the absent class is left out of the average


def test_subgroup_metrics_per_origin_and_sorted():
    joined = joined_rows(
        [("UA", "SFO", ON, ON), ("AA", "JFK", ON, ON), ("AA", "ATL", MOD, ON)]
    )
    records = compute_subgroup_metrics(joined, min_samples=1)
    keys = [(r["group_type"], r["group_value"]) for r in records]
    assert keys == [
        ("airline", "AA"),
        ("airline", "UA"),
        ("origin", "ATL"),
        ("origin", "JFK"),
        ("origin", "SFO"),
    ]
    assert by_group(records, "origin")["ATL"]["recall"][MOD] == 0.0


def test_subgroup_metrics_skip_small_groups():
    joined = joined_rows([("AA", "JFK", ON, ON)] * 3 + [("DL", "JFK", ON, ON)] * 2)
    records = compute_subgroup_metrics(joined, min_samples=3)
    assert [(r["group_type"], r["group_value"]) for r in records] == [
        ("airline", "AA"),
        ("origin", "JFK"),
    ]
    with pytest.raises(ValueError, match="min_samples"):
        compute_subgroup_metrics(joined, min_samples=0)


def test_evaluate_round_writes_subgroups_per_model_version(local_mlflow, tmp_path):
    preds = pd.DataFrame(
        [
            logged(ON, carrier="AA", dep=900, model_version=3),
            logged(MOD, carrier="AA", dep=1000, model_version=3),
            logged(ON, carrier="DL", dep=900, model_version=4),
        ]
    )
    truth = pd.DataFrame(
        [
            flight(carrier="AA", dep=900, ARR_DELAY_CLASS=1),
            flight(carrier="AA", dep=1000, ARR_DELAY_CLASS=1),
            flight(carrier="DL", dep=900, ARR_DELAY_CLASS=1),
        ]
    )
    out = tmp_path / "metrics.json"
    run_ids = evaluate_round(
        preds, truth, round_id="5", metrics_path=out, min_subgroup_samples=2
    )

    data = json.loads(out.read_text(encoding="utf-8"))  # strict JSON (no NaN)
    assert data["subgroup_min_samples"] == 2
    v3 = data["models"]["3"]["subgroups"]
    assert [(s["group_type"], s["group_value"]) for s in v3] == [
        ("airline", "AA"),
        ("origin", "JFK"),
    ]
    assert v3[0]["n_samples"] == 2
    assert v3[0]["recall"] == {ON: 0.5, MOD: None, SEV: None}
    assert data["models"]["4"]["subgroups"] == []  # 1 flight < min samples

    run = mlflow.get_run(run_ids["3"])
    assert run.data.metrics["subgroup_airline_count"] == 1
    assert run.data.metrics["subgroup_airline_f1_macro_min"] == pytest.approx(
        v3[0]["f1_macro"]
    )
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run_ids["3"])]
    assert "subgroups_round_5.json" in artifacts


def test_evaluate_round_rejects_invalid_min_subgroup_samples(local_mlflow):
    preds = pd.DataFrame([logged(ON)])
    truth = pd.DataFrame([flight(ARR_DELAY_CLASS=1)])
    with pytest.raises(ValueError, match="min_subgroup_samples"):
        evaluate_round(preds, truth, round_id="1", min_subgroup_samples=0)


def test_evaluate_round_validates_before_writing_joined(local_mlflow, tmp_path):
    preds = pd.DataFrame([logged(ON)])
    truth = pd.DataFrame([flight(ARR_DELAY_CLASS=1)])
    out = tmp_path / "joined.parquet"
    with pytest.raises(ValueError, match="min_subgroup_samples"):
        evaluate_round(
            preds, truth, round_id="1", joined_path=out, min_subgroup_samples=0
        )
    assert not out.exists()


def test_evaluate_joined_round_uses_released_label_count(local_mlflow, tmp_path):
    joined = joined_rows([("AA", "JFK", ON, ON), ("DL", "ATL", MOD, ON)])
    joined["model_version"] = "7"
    out = tmp_path / "metrics.json"
    run_ids = evaluate_joined_round(
        joined, "9", n_labels=4, metrics_path=out, min_subgroup_samples=1
    )

    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(run_ids) == {"7"}
    assert data["label_coverage"] == 0.5
    assert len(data["models"]["7"]["subgroups"]) == 4
    with pytest.raises(ValueError, match="n_labels"):
        evaluate_joined_round(joined, "9", n_labels=0)


def test_json_safe_handles_non_finite_and_numpy_values():
    out = _json_safe(
        {
            "inf": float("inf"),
            "ninf": [float("-inf")],
            "nan32": np.float32("nan"),
            "half": np.float32(0.5),
            "count": np.int64(3),
        }
    )
    assert out == {"inf": None, "ninf": [None], "nan32": None, "half": 0.5, "count": 3}
    assert type(out["half"]) is float and type(out["count"]) is int
    json.dumps(out, allow_nan=False)


def test_load_request_logs_skips_empty_files(tmp_path):
    (tmp_path / "requests-2026-01-04.jsonl").touch()
    with pytest.raises(ValueError, match="empty"):
        load_request_logs(tmp_path)

    pd.DataFrame([logged(ON)]).to_json(
        tmp_path / "requests-2026-01-05.jsonl", orient="records", lines=True
    )
    logs = load_request_logs(tmp_path)
    assert len(logs) == 1
    assert "OP_UNIQUE_CARRIER" in logs.columns
