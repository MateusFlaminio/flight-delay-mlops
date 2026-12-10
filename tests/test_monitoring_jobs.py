"""The VM2 monitoring-jobs loop: drift detection plus the daily live-label round."""

import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from serving.request_log import log_batch, log_labels

ROOT = Path(__file__).resolve().parents[1]
VM2_COMPOSE = ROOT / "infrastructure/vm2_production/docker-compose.yml"


def jobs_service() -> dict:
    return yaml.safe_load(VM2_COMPOSE.read_text())["services"]["monitoring-jobs"]


def loop_script(data: Path) -> str:
    """One pass of the compose loop, as sh sees it, with /data moved to ``data``."""
    command = jobs_service()["command"][-1]
    script = command.replace("$$", "$").replace("/data/", f"{data}/")
    assert 'sleep "${DRIFT_INTERVAL_SECONDS}"' in script
    return script.replace('sleep "${DRIFT_INTERVAL_SECONDS}"', "exit 0")


def run_pass(tmp_path: Path, data: Path) -> str:
    """Run one loop pass in ``sh`` against ``data``; returns its stdout."""
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(ROOT),
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db",
        "GIT_PYTHON_REFRESH": "quiet",
        "DRIFT_WINDOW_DAYS": "7",
        "EVAL_MIN_SUBGROUP_SAMPLES": "1",
        "EVAL_CATCHUP_DAYS": "7",
        # nothing listens here: the round is scored without a version filter
        "SERVING_HEALTH_URL": "http://127.0.0.1:9/health",
        "REQUEST_LOG_COMPRESS_AFTER_DAYS": "8",
        "REQUEST_LOG_DELETE_AFTER_DAYS": "0",
    }
    result = subprocess.run(
        ["sh", "-c", loop_script(data)],
        check=False,
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def log_day(request_id: str, days_ago: int, *, with_predictions: bool = True) -> str:
    """Log one live batch (optional) and its labels ``days_ago`` days back."""
    when = datetime.now(UTC) - timedelta(days=days_ago)
    if with_predictions:
        log_batch(
            request_id=request_id,
            received_at=when,
            model_uri="models:/flight_delay_model@production",
            model_version="20",
            mode="live",
            records=[
                {"OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "FL_DATE": "2026-12-08"}
            ]
            * 2,
            predictions=["on_time", "severe_delay"],
        )
    log_labels(request_id, when, "live", ["on_time", "on_time"])
    return when.date().isoformat()


def test_monitoring_jobs_reads_the_labels_and_writes_rounds():
    service = jobs_service()
    command = service["command"][-1]
    assert "python -m src.monitoring.evaluation" in command
    assert "--live-labels /data/request_logs" in command
    assert '--output-metrics "/data/monitoring/rounds/round_$${DAY}.json"' in command
    assert '--model-version "$${VERSION}"' in command
    # writable: the retention step gzips old days in place
    assert "request_logs:/data/request_logs" in service["volumes"]
    assert "monitoring_data:/data/monitoring" in service["volumes"]
    env = dict(item.split("=", 1) for item in service["environment"])
    assert env["EVAL_MIN_SUBGROUP_SAMPLES"] == "${EVAL_MIN_SUBGROUP_SAMPLES:-200}"
    assert env["SERVING_HEALTH_URL"] == "http://serving-api:8000/health"
    assert env["EVAL_CATCHUP_DAYS"] == "${EVAL_CATCHUP_DAYS:-7}"


def test_monitoring_jobs_compresses_old_logs_before_drift():
    service = jobs_service()
    command = service["command"][-1]
    retention = command.index("python -m src.monitoring.request_logs")
    assert retention < command.index("python -m src.monitoring.drift_detection")
    assert '--compress-after-days "$${REQUEST_LOG_COMPRESS_AFTER_DAYS}"' in command
    env = dict(item.split("=", 1) for item in service["environment"])
    # above the 7-day drift window and the evaluation lookback; deleting is opt-in
    assert env["REQUEST_LOG_COMPRESS_AFTER_DAYS"] == (
        "${REQUEST_LOG_COMPRESS_AFTER_DAYS:-8}"
    )
    assert env["REQUEST_LOG_DELETE_AFTER_DAYS"] == "${REQUEST_LOG_DELETE_AFTER_DAYS:-0}"


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")
def test_one_pass_scores_yesterday_once(tmp_path, monkeypatch):
    data = tmp_path / "data"
    logs = data / "request_logs"
    monkeypatch.setenv("REQUEST_LOG_DIR", str(logs))
    yesterday = datetime.now(UTC) - timedelta(days=1)
    log_batch(
        request_id="r1",
        received_at=yesterday,
        model_uri="models:/flight_delay_model@production",
        model_version="20",
        mode="live",
        records=[{"OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "FL_DATE": "2026-12-08"}]
        * 2,
        predictions=["on_time", "severe_delay"],
    )
    log_labels("r1", yesterday, "live", ["on_time", "on_time"])
    old = logs / "requests-2026-01-01.jsonl"
    old.write_text('{"request_id": "x", "mode": "live"}\n', encoding="utf-8")

    first = run_pass(tmp_path, data)

    assert "Compressed requests-2026-01-01.jsonl.gz" in first
    assert not old.exists()
    assert (logs / "requests-2026-01-01.jsonl.gz").is_file()
    assert (logs / f"requests-{yesterday.date().isoformat()}.jsonl").is_file()

    day = yesterday.date().isoformat()
    assert f"Round {day}, model version 20" in first
    assert (data / "monitoring" / "rounds" / f"round_{day}.json").is_file()
    assert (data / "monitoring" / "rounds_done" / day).exists()

    assert "Round" not in run_pass(tmp_path, data)  # the day is done: no second round


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")
def test_missed_days_are_scored_oldest_first(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("REQUEST_LOG_DIR", str(data / "request_logs"))
    too_old = log_day("r8", 8)  # outside EVAL_CATCHUP_DAYS
    missed = log_day("r3", 3)  # e.g. the container was down that midnight
    failing = log_day("r2", 2, with_predictions=False)  # no prediction matches yet
    newest = log_day("r1", 1)
    done = data / "monitoring" / "rounds_done"

    first = run_pass(tmp_path, data)

    assert f"Round {too_old}" not in first
    assert f"Round {missed}, model version 20" in first
    assert f"evaluation of {failing} failed" in first
    # a newer day waits behind a failed one, so it is never scored before it
    assert f"Round {newest}" not in first
    assert sorted(p.name for p in done.iterdir()) == [missed]

    log_day("r2", 2)  # the predictions turn up (labels are posted again)
    second = run_pass(tmp_path, data)

    assert f"Round {missed}" not in second
    assert second.index(f"Round {failing}") < second.index(f"Round {newest}")
    assert sorted(p.name for p in done.iterdir()) == sorted([missed, failing, newest])
