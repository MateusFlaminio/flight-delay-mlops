"""Alertmanager webhook receiver that logs alert notifications.

The local notification channel for VM2: Alertmanager POSTs each grouped
notification (webhook payload version 4) to /alerts. Each alert is logged as one
line on stdout (`docker logs flight-delay-alert-webhook`) and the full payload is
appended to ALERT_LOG_DIR/alerts.jsonl with the time it was received. A failed
log write is logged and never turns into a non-2xx reply, so Alertmanager does
not retry forever because of a full disk.

Usage:
    python -m src.monitoring.alert_webhook [--log-dir data/alerts] [--port 9102]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = "data/alerts"
DEFAULT_PORT = 9102
ALERT_PATH = "/alerts"
ALERT_LOG_FILE = "alerts.jsonl"
MAX_BODY_BYTES = 1_000_000

_write_lock = threading.Lock()


def summarize(payload: dict) -> list[str]:
    """One human-readable line per alert in an Alertmanager webhook payload."""
    lines = []
    for alert in payload.get("alerts") or []:
        if not isinstance(alert, dict):
            continue
        labels = alert.get("labels") or {}
        annotations = alert.get("annotations") or {}
        extra = {
            key: value
            for key, value in labels.items()
            if key not in {"alertname", "severity", "component"}
        }
        lines.append(
            f"[{str(alert.get('status', payload.get('status', '?'))).upper()}] "
            f"{labels.get('severity', '?')}/{labels.get('component', '?')} "
            f"{labels.get('alertname', '?')} {extra}: "
            f"{annotations.get('summary', '')}"
        )
    return lines


def append_payload(log_dir: Path, payload: dict) -> bool:
    """Append the payload to alerts.jsonl; return False (never raise) on failure."""
    record = {"received_at": datetime.now(UTC).isoformat(), **payload}
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        with _write_lock, (log_dir / ALERT_LOG_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError as exc:
        logger.error("Could not write alert log in %s: %s", log_dir, exc)
        return False
    return True


def make_handler(log_dir: Path) -> type[BaseHTTPRequestHandler]:
    class AlertHandler(BaseHTTPRequestHandler):
        def _reply(self, status: HTTPStatus, body: str = "") -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(HTTPStatus.OK, "ok")
            else:
                self._reply(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != ALERT_PATH:
                self._reply(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY_BYTES:
                self._reply(HTTPStatus.BAD_REQUEST, "missing or oversized body")
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except ValueError:
                self._reply(HTTPStatus.BAD_REQUEST, "body is not JSON")
                return
            if not isinstance(payload, dict) or not isinstance(
                payload.get("alerts"), list
            ):
                self._reply(HTTPStatus.BAD_REQUEST, "expected an Alertmanager payload")
                return

            for line in summarize(payload):
                logger.warning("ALERT %s", line)
            append_payload(log_dir, payload)
            self._reply(HTTPStatus.OK, "ok")

        def log_message(self, format: str, *args) -> None:
            logger.debug("%s - %s", self.address_string(), format % args)

    return AlertHandler


def make_server(log_dir: str | Path, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(Path(log_dir)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(os.getenv("ALERT_LOG_DIR", DEFAULT_LOG_DIR)),
        help="Directory for alerts.jsonl",
    )
    parser.add_argument("--host", default=os.getenv("ALERT_WEBHOOK_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("ALERT_WEBHOOK_PORT", DEFAULT_PORT))
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    server = make_server(args.log_dir, args.host, args.port)
    logger.info("Receiving alerts on :%d%s -> %s", args.port, ALERT_PATH, args.log_dir)
    server.serve_forever()


if __name__ == "__main__":
    main()
