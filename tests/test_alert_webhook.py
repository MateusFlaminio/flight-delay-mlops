"""Tests for the Alertmanager webhook receiver (src/monitoring/alert_webhook.py)."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from src.monitoring import alert_webhook
from src.monitoring.alert_webhook import make_server, summarize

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
