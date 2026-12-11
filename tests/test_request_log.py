"""Request log tests."""

import json
from datetime import UTC, datetime

from serving.request_log import log_batch, log_labels

RECORD = {"ORIGIN": "JFK", "DEST": "LAX", "DISTANCE": 2475.0}
WHEN = datetime(2024, 1, 15, 8, 30, tzinfo=UTC)


def write(**overrides) -> None:
    args = {
        "request_id": "abc",
        "received_at": WHEN,
        "model_uri": "models:/m@production",
        "model_version": "3",
        "mode": "live",
        "records": [RECORD, RECORD],
        "predictions": ["on_time", "severe_delay"],
    }
    log_batch(**{**args, **overrides})


def test_writes_one_line_per_flight_in_daily_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path))

    write()

    path = tmp_path / "requests-2024-01-15.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[1] == {
        "request_id": "abc",
        "row_index": 1,
        "received_at": "2024-01-15T08:30:00+00:00",
        "model_uri": "models:/m@production",
        "model_version": "3",
        "mode": "live",
        **RECORD,
        "prediction": "severe_delay",
    }


def test_appends_across_calls_and_creates_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path / "nested" / "logs"))

    write()
    write(request_id="def")

    path = tmp_path / "nested" / "logs" / "requests-2024-01-15.jsonl"
    assert len(path.read_text().splitlines()) == 4


def test_empty_batch_writes_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path))

    write(records=[], predictions=[])

    assert list(tmp_path.iterdir()) == []


def test_length_mismatch_is_logged_and_writes_nothing(
    tmp_path, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path))

    write(predictions=["on_time"])  # two records; must not raise

    assert list(tmp_path.iterdir()) == []
    assert "Could not write request log" in caplog.text


def test_never_raises_on_write_failure(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("REQUEST_LOG_DIR", str(blocker))

    write()  # must not raise


def test_log_labels_writes_one_line_per_request_in_daily_file(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path))

    log_labels("abc", WHEN, "live", ["on_time", "severe_delay"])
    log_labels("def", WHEN, "sandbox", ["moderate_delay"])

    path = tmp_path / "labels-2024-01-15.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines == [
        {
            "request_id": "abc",
            "received_at": "2024-01-15T08:30:00+00:00",
            "mode": "live",
            "labels": ["on_time", "severe_delay"],
        },
        {
            "request_id": "def",
            "received_at": "2024-01-15T08:30:00+00:00",
            "mode": "sandbox",
            "labels": ["moderate_delay"],
        },
    ]


def test_log_labels_never_raises(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("REQUEST_LOG_DIR", str(blocker))

    log_labels("abc", WHEN, "live", ["on_time"])  # must not raise
