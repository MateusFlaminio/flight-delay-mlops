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


def test_monitoring_jobs_reads_the_labels_and_writes_rounds():
    service = jobs_service()
    command = service["command"][-1]
    assert "python -m src.monitoring.evaluation" in command
    assert "--live-labels /data/request_logs" in command
    assert '--output-metrics "/data/monitoring/rounds/round_$${DAY}.json"' in command
    assert '--model-version "$${VERSION}"' in command
    assert "request_logs:/data/request_logs:ro" in service["volumes"]
    assert "monitoring_data:/data/monitoring" in service["volumes"]
    env = dict(item.split("=", 1) for item in service["environment"])
    assert env["EVAL_MIN_SUBGROUP_SAMPLES"] == "${EVAL_MIN_SUBGROUP_SAMPLES:-200}"
    assert env["SERVING_HEALTH_URL"] == "http://serving-api:8000/health"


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

    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(ROOT),
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db",
        "GIT_PYTHON_REFRESH": "quiet",
        "DRIFT_WINDOW_DAYS": "7",
        "EVAL_MIN_SUBGROUP_SAMPLES": "1",
        # nothing listens here: the round is scored without a version filter
        "SERVING_HEALTH_URL": "http://127.0.0.1:9/health",
    }
    script = loop_script(data)

    def run() -> str:
        result = subprocess.run(
            ["sh", "-c", script],
            check=False,
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    first = run()

    day = yesterday.date().isoformat()
    assert f"Round {day}, model version 20" in first
    assert (data / "monitoring" / "rounds" / f"round_{day}.json").is_file()
    assert (data / "monitoring" / "rounds_done" / day).exists()

    assert "Round" not in run()  # the day is done: no second round
