"""Tests for rounds from the live labels (src/monitoring/delayed_labels.py)."""

import json
from datetime import UTC, date, datetime

import mlflow
import pandas as pd
import pytest

from serving.request_log import log_batch, log_labels
from src.monitoring import evaluation
from src.monitoring.delayed_labels import (
    _request_id_of,
    evaluate_live_round,
    join_live_labels,
    load_live_labels,
    load_predictions_for_requests,
)
from src.monitoring.exporter import _latest_round

ON, MOD, SEV = "on_time", "moderate_delay", "severe_delay"
DAY1 = datetime(2026, 12, 8, 10, tzinfo=UTC)
DAY2 = datetime(2026, 12, 9, 10, tzinfo=UTC)


def flight(carrier="AA", origin="JFK") -> dict:
    return {
        "DAY_OF_WEEK": 2,
        "FL_DATE": "2026-12-08",
        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": origin,
        "ORIGIN_CITY_NAME": "New York, NY",
        "DEST": "LAX",
        "DEST_CITY_NAME": "Los Angeles, CA",
        "CRS_DEP_TIME": 900,
        "CRS_ARR_TIME": 1200,
        "DISTANCE": 2475.0,
    }


def serve(request_id, predictions, *, when=DAY1, mode="live", version="20"):
    log_batch(
        request_id=request_id,
        received_at=when,
        model_uri="models:/flight_delay_model@production",
        model_version=version,
        mode=mode,
        records=[flight() for _ in predictions],
        predictions=predictions,
    )


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    directory = tmp_path / "request_logs"
    monkeypatch.setenv("REQUEST_LOG_DIR", str(directory))
    return directory


@pytest.fixture
def local_mlflow(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    yield
    mlflow.set_tracking_uri(None)


def test_load_live_labels_explodes_and_drops_sandbox(log_dir):
    log_labels("r1", DAY2, "live", [ON, SEV])
    log_labels("r2", DAY2, "sandbox", [MOD])

    labels = load_live_labels(log_dir)

    assert labels[["request_id", "row_index", "y_true"]].to_dict("records") == [
        {"request_id": "r1", "row_index": 0, "y_true": ON},
        {"request_id": "r1", "row_index": 1, "y_true": SEV},
    ]


def test_load_live_labels_keeps_the_last_post_of_a_request(log_dir):
    log_labels("r1", DAY2, "live", [ON])
    log_labels("r1", DAY2.replace(hour=11), "live", [SEV])

    labels = load_live_labels(log_dir)

    assert labels["y_true"].tolist() == [SEV]


def test_load_live_labels_reads_the_batch_log_format(tmp_path):
    # VM2 ready/labels_*.jsonl and VM1 data/joined keep the outcomes and no file date
    path = tmp_path / "labels_20261209T0000.jsonl"
    rows = [
        {
            "request_id": "r1",
            "mode": "live",
            "received_at": DAY2.isoformat(),
            "labels": [MOD, ON],
            "outcomes": [{}, {}],
        },
        {"request_id": "r2", "labels": [SEV]},  # legacy: no mode counts as live
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"truncat')

    labels = load_live_labels(path)

    assert labels["y_true"].tolist() == [MOD, ON, SEV]


def test_load_live_labels_without_live_rows_is_empty(log_dir):
    log_labels("r1", DAY2, "sandbox", [ON])
    assert load_live_labels(log_dir).empty


def test_request_id_fast_path_matches_the_api_format(log_dir):
    serve('quo"te', [ON])
    (line,) = next(log_dir.glob("requests-*.jsonl")).read_text().splitlines()
    assert _request_id_of(line) == 'quo"te'
    assert _request_id_of('{"row_index": 0}') is None


def test_predictions_are_streamed_for_the_labelled_live_requests_only(log_dir):
    serve("r1", [ON, MOD])
    serve("r2", [SEV])
    serve("r3", [ON], mode="sandbox")

    preds = load_predictions_for_requests(log_dir, ["r1", "r3"])

    assert preds[["request_id", "row_index", "prediction"]].to_dict("records") == [
        {"request_id": "r1", "row_index": 0, "prediction": ON},
        {"request_id": "r1", "row_index": 1, "prediction": MOD},
    ]
    assert preds["ORIGIN"].tolist() == ["JFK", "JFK"]


def test_predictions_respect_the_file_date_window(log_dir):
    serve("r1", [ON], when=datetime(2026, 11, 1, tzinfo=UTC))
    serve("r1", [SEV], when=DAY1)

    preds = load_predictions_for_requests(log_dir, ["r1"], since=date(2026, 12, 1))

    assert preds["prediction"].tolist() == [SEV]


def test_a_flight_served_twice_keeps_its_latest_prediction(log_dir):
    serve("r1", [ON], when=DAY1)
    serve("r1", [SEV], when=DAY1.replace(hour=12))

    preds = load_predictions_for_requests(log_dir, ["r1"])

    assert preds["prediction"].tolist() == [SEV]


def test_join_is_exact_on_request_and_row(log_dir):
    serve("r1", [ON, MOD])
    log_labels("r1", DAY2, "live", [ON, SEV, SEV])  # one label too many

    labels = load_live_labels(log_dir)
    joined, n_labels = join_live_labels(
        load_predictions_for_requests(log_dir, ["r1"]), labels, "2026-12-09"
    )

    assert n_labels == 3
    assert joined[["row_index", "y_true", "y_pred"]].to_dict("records") == [
        {"row_index": 0, "y_true": ON, "y_pred": ON},
        {"row_index": 1, "y_true": SEV, "y_pred": MOD},
    ]
    assert set(joined["round_id"]) == {"2026-12-09"}
    assert set(joined["model_version"]) == {"20"}


def test_model_version_filter_removes_other_versions_from_the_count(log_dir):
    serve("old", [ON, ON], version="5")
    serve("new", [MOD], version="20")
    log_labels("old", DAY2, "live", [ON, ON])
    log_labels("new", DAY2, "live", [MOD])
    log_labels("lost", DAY2, "live", [SEV])  # no logged prediction: a join failure

    labels = load_live_labels(log_dir)
    preds = load_predictions_for_requests(log_dir, labels["request_id"].unique())
    joined, n_labels = join_live_labels(preds, labels, "r", model_version=20)

    assert joined["request_id"].tolist() == ["new"]
    assert n_labels == 2  # "new" + "lost"; "old" was served by v5


def test_evaluate_live_round_writes_a_round_the_exporter_reads(
    log_dir, local_mlflow, tmp_path
):
    serve("r1", [ON, MOD, SEV, ON])
    serve("r2", [ON], mode="sandbox")
    log_labels("r1", DAY2, "live", [ON, MOD, ON, ON])
    log_labels("r2", DAY2, "sandbox", [SEV])
    rounds = tmp_path / "monitoring" / "rounds"

    run_ids = evaluate_live_round(
        log_dir / "labels-2026-12-09.jsonl",
        log_dir,
        "2026-12-09",
        metrics_path=rounds / "round_2026-12-09.json",
        joined_path=tmp_path / "joined.parquet",
        min_subgroup_samples=1,
    )

    assert list(run_ids) == ["20"]
    data = _latest_round(rounds)
    assert data["round_id"] == "2026-12-09"
    assert data["label_coverage"] == 1.0
    assert data["models"]["20"]["n_samples"] == 4
    assert data["models"]["20"]["accuracy"] == 0.75
    assert {s["group_type"] for s in data["models"]["20"]["subgroups"]} == {
        "airline",
        "origin",
    }
    assert len(pd.read_parquet(tmp_path / "joined.parquet")) == 4


def test_evaluate_live_round_without_live_labels_returns_none(log_dir, tmp_path):
    serve("r1", [ON])
    log_labels("r1", DAY2, "sandbox", [ON])
    output = tmp_path / "round.json"

    assert (
        evaluate_live_round(
            log_dir / "labels-2026-12-09.jsonl", log_dir, "x", metrics_path=output
        )
        is None
    )
    assert not output.exists()


def test_evaluate_live_round_with_no_match_raises(log_dir):
    serve("r1", [ON])
    log_labels("other", DAY2, "live", [ON])

    with pytest.raises(ValueError, match="No logged prediction matched"):
        evaluate_live_round(log_dir / "labels-2026-12-09.jsonl", log_dir, "x")


def test_cli_scores_a_day_from_the_log_dir(log_dir, local_mlflow, tmp_path, capsys):
    serve("r1", [ON, SEV])
    log_labels("r1", DAY2, "live", [ON, SEV])
    output = tmp_path / "rounds" / "round_2026-12-09.json"

    evaluation.main(
        [
            "--live-labels",
            str(log_dir),
            "--date",
            "2026-12-09",
            "--log-dir",
            str(log_dir),
            "--model-version",
            "20",
            "--min-subgroup-samples",
            "1",
            "--output-metrics",
            str(output),
        ]
    )

    data = json.loads(output.read_text())
    assert data["round_id"] == "2026-12-09"  # defaults to the date
    assert data["models"]["20"]["f1_macro"] == 1.0
    assert "Round 2026-12-09, model version 20" in capsys.readouterr().out


def test_cli_without_a_labels_file_for_the_day_exits_cleanly(log_dir, capsys):
    serve("r1", [ON])

    evaluation.main(
        [
            "--live-labels",
            str(log_dir),
            "--date",
            "2026-12-09",
            "--log-dir",
            str(log_dir),
        ]
    )

    assert "nothing to evaluate" in capsys.readouterr().out


def test_cli_requires_a_round_id_for_a_labels_file(tmp_path):
    path = tmp_path / "labels_x.jsonl"
    path.write_text("")
    with pytest.raises(SystemExit):
        evaluation.main(["--live-labels", str(path)])


def test_cli_label_sources_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        evaluation.main(
            ["--round-id", "1", "--labels", "a.csv", "--live-labels", str(tmp_path)]
        )
