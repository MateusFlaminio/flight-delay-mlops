"""Tests for the Alertmanager webhook receiver (src/monitoring/alert_webhook.py)."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from src.monitoring import alert_webhook
from src.monitoring.alert_webhook import (
    RetrainConfig,
    make_server,
    maybe_dispatch_retrain,
    retrain_alertnames,
    summarize,
)

PAYLOAD = {
    "version": "4",
    "status": "firing",
    "receiver": "webhook-logger",
    "groupLabels": {"alertname": "SubgroupF1Gap", "component": "performance"},
    "alerts": [
        {
            "status": "firing",
            "labels": {
                "alertname": "SubgroupF1Gap",
                "severity": "warning",
                "component": "performance",
                "group_type": "airline",
                "group_value": "AA",
            },
            "annotations": {"summary": "airline AA is served much worse than average"},
        }
    ],
}


@pytest.fixture
def server(tmp_path):
    srv = make_server(tmp_path, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, tmp_path
    srv.shutdown()
    srv.server_close()


def post(srv, path: str, body: bytes) -> int:
    url = f"http://127.0.0.1:{srv.server_address[1]}{path}"
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_alert_payload_is_logged(server):
    srv, log_dir = server
    assert post(srv, "/alerts", json.dumps(PAYLOAD).encode()) == 200

    lines = (log_dir / "alerts.jsonl").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["alerts"][0]["labels"]["group_value"] == "AA"
    assert "received_at" in record


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/alerts", b"not json", 400),
        ("/alerts", b"[1, 2]", 400),
        ("/alerts", b'{"status": "firing"}', 400),
        ("/other", json.dumps(PAYLOAD).encode(), 404),
    ],
)
def test_bad_requests_are_rejected(server, path, body, status):
    srv, log_dir = server
    assert post(srv, path, body) == status
    assert not (log_dir / "alerts.jsonl").exists()


def test_log_write_failure_still_acknowledges(server, monkeypatch):
    srv, _ = server

    def broken_open(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(alert_webhook.Path, "open", broken_open)
    assert post(srv, "/alerts", json.dumps(PAYLOAD).encode()) == 200


def test_summarize_one_line_per_alert():
    (line,) = summarize(PAYLOAD)
    assert line.startswith("[FIRING] warning/performance SubgroupF1Gap")
    assert "'group_value': 'AA'" in line
    assert line.endswith("airline AA is served much worse than average")


# --- continuous training trigger ---------------------------------------------------


def drift_payload(status: str = "firing", name: str = "FeatureDriftDetected") -> dict:
    return {
        "status": status,
        "alerts": [
            {"status": status, "labels": {"alertname": name}, "annotations": {}}
        ],
    }


CONFIG = RetrainConfig(token="secret", repository="owner/repo", cooldown_seconds=3600)


@pytest.fixture
def sent(monkeypatch):
    """Replace the HTTP call to GitHub; collects the requests and answers 204."""
    requests = []

    def fake_send(request):
        requests.append(request)
        return 204

    monkeypatch.setattr(alert_webhook, "_send_dispatch", fake_send)
    return requests


def test_retrain_alertnames_only_firing_and_listed():
    payload = {
        "alerts": [
            {"status": "firing", "labels": {"alertname": "SubgroupF1Gap"}},
            {"status": "firing", "labels": {"alertname": "SubgroupF1Gap"}},
            {"status": "firing", "labels": {"alertname": "FeatureDriftDetected"}},
            {"status": "resolved", "labels": {"alertname": "ModelF1DropVsReference"}},
            {"status": "firing", "labels": {"alertname": "ServingApiDown"}},
        ]
    }
    assert retrain_alertnames(payload, CONFIG.alerts) == [
        "FeatureDriftDetected",
        "SubgroupF1Gap",
    ]


def test_dispatch_sends_event_and_records_time(tmp_path, sent):
    assert maybe_dispatch_retrain(tmp_path, drift_payload(), CONFIG, now=1000.0)

    (request,) = sent
    # workflow_dispatch, not repository_dispatch: the latter always runs on the
    # default branch (dev), which can never promote
    assert request.full_url == (
        "https://api.github.com/repos/owner/repo"
        "/actions/workflows/5_continuous_training.yml/dispatches"
    )
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer secret"
    body = json.loads(request.data)
    assert body["ref"] == "main"
    assert set(body["inputs"]) == {"reason"}
    assert body["inputs"]["reason"].startswith("alert: FeatureDriftDetected (")
    assert float((tmp_path / "last_retrain_dispatch").read_text()) == 1000.0


def test_dispatch_reason_lists_every_retrain_alert(tmp_path, sent):
    payload = {
        "alerts": [
            {"status": "firing", "labels": {"alertname": "SubgroupF1Gap"}},
            {"status": "firing", "labels": {"alertname": "FeatureDriftDetected"}},
        ]
    }
    assert maybe_dispatch_retrain(tmp_path, payload, CONFIG, now=1000.0)
    reason = json.loads(sent[0].data)["inputs"]["reason"]
    assert reason.startswith("alert: FeatureDriftDetected, SubgroupF1Gap (")


def test_no_dispatch_without_config_or_matching_alert(tmp_path, sent):
    assert not maybe_dispatch_retrain(tmp_path, drift_payload(), None)
    assert not maybe_dispatch_retrain(tmp_path, drift_payload("resolved"), CONFIG)
    assert not maybe_dispatch_retrain(
        tmp_path, drift_payload(name="ServingApiDown"), CONFIG
    )
    assert sent == []


def test_cooldown_blocks_a_second_dispatch(tmp_path, sent):
    assert maybe_dispatch_retrain(tmp_path, drift_payload(), CONFIG, now=1000.0)
    assert not maybe_dispatch_retrain(
        tmp_path, drift_payload(), CONFIG, now=1000.0 + 3599
    )
    assert maybe_dispatch_retrain(tmp_path, drift_payload(), CONFIG, now=1000.0 + 3600)
    assert len(sent) == 2


def test_github_error_is_not_recorded_and_not_raised(tmp_path, monkeypatch):
    def failing(request):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(alert_webhook, "_send_dispatch", failing)
    assert not maybe_dispatch_retrain(tmp_path, drift_payload(), CONFIG, now=1000.0)
    assert not (tmp_path / "last_retrain_dispatch").exists()


def test_unexpected_status_is_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(alert_webhook, "_send_dispatch", lambda request: 500)
    assert not maybe_dispatch_retrain(tmp_path, drift_payload(), CONFIG, now=1000.0)
    assert not (tmp_path / "last_retrain_dispatch").exists()


def test_from_env(monkeypatch):
    for name in (
        "RETRAIN_DISPATCH_TOKEN",
        "GITHUB_REPOSITORY",
        "RETRAIN_ALERTS",
        "RETRAIN_WORKFLOW",
        "RETRAIN_REF",
        "GITHUB_API_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    assert RetrainConfig.from_env() is None

    monkeypatch.setenv("RETRAIN_DISPATCH_TOKEN", "t")
    assert RetrainConfig.from_env() is None  # repository still missing

    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    config = RetrainConfig.from_env()
    assert config.ref == "main"
    assert config.workflow == "5_continuous_training.yml"
    assert config.dispatch_url.endswith(
        "/repos/o/r/actions/workflows/5_continuous_training.yml/dispatches"
    )

    monkeypatch.setenv("RETRAIN_ALERTS", "A, B")
    monkeypatch.setenv("RETRAIN_COOLDOWN_SECONDS", "60")
    monkeypatch.setenv("RETRAIN_REF", "dev")
    config = RetrainConfig.from_env()
    assert config.alerts == {"A", "B"}
    assert config.cooldown_seconds == 60
    assert config.ref == "dev"


def test_server_dispatches_after_replying(tmp_path, monkeypatch):
    called = threading.Event()

    def fake_send(request):
        called.set()
        return 204

    monkeypatch.setattr(alert_webhook, "_send_dispatch", fake_send)
    srv = make_server(tmp_path, "127.0.0.1", 0, CONFIG)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert post(srv, "/alerts", json.dumps(drift_payload()).encode()) == 200
        assert called.wait(timeout=5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_still_acknowledges_when_github_is_down(tmp_path, monkeypatch):
    attempted = threading.Event()

    def failing(request):
        attempted.set()
        raise urllib.error.URLError("down")

    monkeypatch.setattr(alert_webhook, "_send_dispatch", failing)
    srv = make_server(tmp_path, "127.0.0.1", 0, CONFIG)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert post(srv, "/alerts", json.dumps(drift_payload()).encode()) == 200
        assert attempted.wait(timeout=5)
        assert (tmp_path / "alerts.jsonl").exists()
    finally:
        srv.shutdown()
        srv.server_close()
