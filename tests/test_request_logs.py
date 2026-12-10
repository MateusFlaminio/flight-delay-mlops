"""Streaming reads and retention of the request logs (src/monitoring/request_logs.py)."""

import gzip
import json
from datetime import date

import pandas as pd
import pytest

from src.monitoring.drift_detection import _read_table
from src.monitoring.evaluation import load_request_logs
from src.monitoring.request_logs import (
    compress_old_logs,
    delete_old_logs,
    iter_log_rows,
    list_log_files,
    log_file_date,
    main,
    read_log_rows,
    rows_to_frame,
)

TODAY = date(2026, 12, 10)


def write(path, rows, *, compact=False):
    separators = (",", ":") if compact else None
    text = "".join(json.dumps(r, separators=separators) + "\n" for r in rows)
    if path.name.endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def flight(mode="live", carrier="AA", **extra):
    return {
        "request_id": "r",
        "mode": mode,
        "OP_UNIQUE_CARRIER": carrier,
        "CRS_DEP_TIME": 900,
        **extra,
    }


def test_log_file_date_reads_plain_and_gzipped_names(tmp_path):
    assert log_file_date(tmp_path / "requests-2026-12-09.jsonl") == date(2026, 12, 9)
    assert log_file_date(tmp_path / "requests-2026-12-09.jsonl.gz") == date(2026, 12, 9)
    assert log_file_date(tmp_path / "requests-1.jsonl") is None


def test_list_log_files_has_one_file_per_day_and_prefers_the_plain_one(tmp_path):
    write(tmp_path / "requests-2026-12-01.jsonl.gz", [flight()])
    write(tmp_path / "requests-2026-12-02.jsonl", [flight()])
    write(tmp_path / "requests-2026-12-02.jsonl.gz", [flight()])  # interrupted
    write(tmp_path / "labels-2026-12-02.jsonl", [{}])
    (tmp_path / "requests-2026-12-03.jsonl.gz.tmp").write_bytes(b"")

    assert [p.name for p in list_log_files(tmp_path)] == [
        "requests-2026-12-01.jsonl.gz",
        "requests-2026-12-02.jsonl",
    ]


def test_live_only_drops_sandbox_in_both_json_styles(tmp_path):
    path = tmp_path / "requests-2026-12-09.jsonl"
    write(path, [flight("sandbox", "DL"), flight("live", "AA")])
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(flight("sandbox", "B6"), separators=(",", ":")) + "\n")
        handle.write(json.dumps(flight(" Sandbox ", "WN")) + "\n")  # parsed rule
        handle.write(json.dumps({"OP_UNIQUE_CARRIER": "UA"}) + "\n")  # legacy: live
        handle.write("\n{not json\n")

    live = [row["OP_UNIQUE_CARRIER"] for row in iter_log_rows([path])]
    everything = [
        row["OP_UNIQUE_CARRIER"] for row in iter_log_rows([path], live_only=False)
    ]

    assert live == ["AA", "UA"]
    assert everything == ["DL", "AA", "B6", "WN", "UA"]


def test_line_filter_skips_lines_before_parsing(tmp_path):
    path = tmp_path / "requests-2026-12-09.jsonl"
    write(path, [flight(carrier="AA"), flight(carrier="DL")])

    rows = list(iter_log_rows([path], line_filter=lambda line: "DL" in line))

    assert [row["OP_UNIQUE_CARRIER"] for row in rows] == ["DL"]


def test_rows_to_frame_pads_missing_keys_and_keeps_only_the_columns_asked():
    rows = [{"a": 1, "b": "x"}, {"a": 2, "c": True}, {"b": "y"}]

    frame = rows_to_frame(iter(rows))
    assert frame.columns.tolist() == ["a", "b", "c"]
    assert frame["a"].tolist()[:2] == [1, 2]
    assert frame["b"].tolist()[::2] == ["x", "y"]
    assert frame["c"].tolist()[1] is True
    # missing values are NaN, as pd.read_json gave before
    assert frame.isna().to_numpy().tolist() == [
        [False, False, True],
        [False, True, False],
        [True, False, True],
    ]
    assert rows_to_frame(iter(rows), columns=["a"]).columns.tolist() == ["a"]
    assert rows_to_frame(iter([])).empty


def test_read_log_rows_keeps_hhmm_times_as_ints(tmp_path):
    path = tmp_path / "requests-2026-12-09.jsonl.gz"
    write(path, [flight(), flight()])

    frame = read_log_rows([path], columns=["CRS_DEP_TIME"])

    assert frame["CRS_DEP_TIME"].tolist() == [900, 900]
    assert pd.api.types.is_integer_dtype(frame["CRS_DEP_TIME"])


def test_compress_old_logs_gzips_only_days_past_the_threshold(tmp_path):
    old = tmp_path / "requests-2026-12-01.jsonl"
    recent = tmp_path / "requests-2026-12-02.jsonl"
    today = tmp_path / "requests-2026-12-10.jsonl"
    undated = tmp_path / "requests-1.jsonl"
    for path in (old, recent, today, undated):
        write(path, [flight(carrier=path.stem)])
    (tmp_path / "requests-2026-11-30.jsonl.gz.tmp").write_bytes(b"partial")

    compressed = compress_old_logs(tmp_path, older_than_days=8, today=TODAY)

    assert [p.name for p in compressed] == ["requests-2026-12-01.jsonl.gz"]
    assert not old.exists()
    assert recent.exists() and today.exists() and undated.exists()
    assert not (tmp_path / "requests-2026-11-30.jsonl.gz.tmp").exists()
    rows = list(iter_log_rows([compressed[0]]))
    assert rows == [flight(carrier="requests-2026-12-01")]
    # idempotent
    assert compress_old_logs(tmp_path, older_than_days=8, today=TODAY) == []


def test_compress_and_delete_reject_a_zero_threshold(tmp_path):
    with pytest.raises(ValueError):
        compress_old_logs(tmp_path, older_than_days=0)
    with pytest.raises(ValueError):
        delete_old_logs(tmp_path, older_than_days=0)


def test_delete_old_logs_removes_both_forms(tmp_path):
    write(tmp_path / "requests-2026-09-01.jsonl.gz", [flight()])
    write(tmp_path / "requests-2026-09-02.jsonl", [flight()])
    write(tmp_path / "requests-2026-12-09.jsonl", [flight()])
    write(tmp_path / "labels-2026-09-01.jsonl", [{}])

    deleted = delete_old_logs(tmp_path, older_than_days=90, today=TODAY)

    assert sorted(p.name for p in deleted) == [
        "requests-2026-09-01.jsonl.gz",
        "requests-2026-09-02.jsonl",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "labels-2026-09-01.jsonl",
        "requests-2026-12-09.jsonl",
    ]


def test_cli_with_zero_days_changes_nothing(tmp_path, capsys):
    write(tmp_path / "requests-2020-01-01.jsonl", [flight()])

    main(
        [
            "--log-dir",
            str(tmp_path),
            "--compress-after-days",
            "0",
            "--delete-after-days",
            "0",
        ]
    )

    assert (tmp_path / "requests-2020-01-01.jsonl").exists()
    assert capsys.readouterr().out == ""


def test_monitoring_readers_accept_gzipped_days(tmp_path):
    write(tmp_path / "requests-2026-12-01.jsonl.gz", [flight(carrier="AA")])
    write(
        tmp_path / "requests-2026-12-09.jsonl",
        [flight(carrier="DL"), flight("sandbox", "UA")],
        compact=True,
    )

    logs = load_request_logs(tmp_path)
    assert logs["OP_UNIQUE_CARRIER"].tolist() == ["AA", "DL"]

    drift_input = _read_table(tmp_path, live_only=True, columns=["OP_UNIQUE_CARRIER"])
    assert drift_input.to_dict("list") == {"OP_UNIQUE_CARRIER": ["AA", "DL"]}

    window = _read_table(tmp_path, window_days=7, today=TODAY)
    assert window["OP_UNIQUE_CARRIER"].tolist() == ["DL", "UA"]


def test_load_request_logs_with_only_sandbox_rows_is_an_error(tmp_path):
    write(tmp_path / "requests-2026-12-09.jsonl", [flight("sandbox")])
    with pytest.raises(ValueError, match="no live rows"):
        load_request_logs(tmp_path)
