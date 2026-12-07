"""Alertmanager webhook receiver that logs alert notifications.

The local notification channel for VM2: Alertmanager POSTs each grouped
notification (webhook payload version 4) to /alerts. Each alert is logged as one
line on stdout (`docker logs flight-delay-alert-webhook`) and the full payload is
appended to ALERT_LOG_DIR/alerts.jsonl with the time it was received. A failed
log write is logged and never turns into a non-2xx reply, so Alertmanager does
not retry forever because of a full disk.

Continuous training: when RETRAIN_DISPATCH_TOKEN and GITHUB_REPOSITORY are set, a
firing alert from RETRAIN_ALERTS (drift / performance degradation) also starts
workflow 5_continuous_training.yml with a `workflow_dispatch` on RETRAIN_REF
(default `main`, the only ref that may promote). `repository_dispatch` is not used:
it always runs on the default branch, which is `dev` here. At most one run is
started per RETRAIN_COOLDOWN_SECONDS, so a burst of alerts cannot start a burst of
retrainings. The dispatch runs after the reply and never affects it.

Usage:
    python -m src.monitoring.alert_webhook [--log-dir data/alerts] [--port 9102]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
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

DEFAULT_RETRAIN_ALERTS = (
    "FeatureDriftDetected",
    "ModelF1DropVsReference",
    "SubgroupF1Gap",
)
DEFAULT_COOLDOWN_SECONDS = 6 * 3600
DEFAULT_GITHUB_API_URL = "https://api.github.com"
DEFAULT_RETRAIN_WORKFLOW = "5_continuous_training.yml"
DEFAULT_RETRAIN_REF = "main"
LAST_DISPATCH_FILE = "last_retrain_dispatch"
DISPATCH_TIMEOUT_SECONDS = 10

_write_lock = threading.Lock()
_dispatch_lock = threading.Lock()


@dataclass(frozen=True)
class RetrainConfig:
    """How to start a retraining on GitHub from an alert."""

    token: str
    repository: str  # owner/repo
    api_url: str = DEFAULT_GITHUB_API_URL
    workflow: str = DEFAULT_RETRAIN_WORKFLOW
    ref: str = DEFAULT_RETRAIN_REF
    alerts: frozenset[str] = frozenset(DEFAULT_RETRAIN_ALERTS)
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS

    @property
    def dispatch_url(self) -> str:
        return (
            f"{self.api_url.rstrip('/')}/repos/{self.repository}"
            f"/actions/workflows/{self.workflow}/dispatches"
        )

    @classmethod
    def from_env(cls) -> RetrainConfig | None:
        """None (retraining trigger disabled) unless the token and repository are set."""
        token = os.getenv("RETRAIN_DISPATCH_TOKEN", "").strip()
        repository = os.getenv("GITHUB_REPOSITORY", "").strip()
        if not token or not repository:
            return None
        names = os.getenv("RETRAIN_ALERTS", "")
        alerts = {n.strip() for n in names.split(",") if n.strip()}
        return cls(
            token=token,
            repository=repository,
            api_url=os.getenv("GITHUB_API_URL") or DEFAULT_GITHUB_API_URL,
            workflow=os.getenv("RETRAIN_WORKFLOW") or DEFAULT_RETRAIN_WORKFLOW,
            ref=os.getenv("RETRAIN_REF") or DEFAULT_RETRAIN_REF,
            alerts=frozenset(alerts or DEFAULT_RETRAIN_ALERTS),
            cooldown_seconds=int(
                os.getenv("RETRAIN_COOLDOWN_SECONDS", DEFAULT_COOLDOWN_SECONDS)
            ),
        )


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


def retrain_alertnames(payload: dict, alerts: frozenset[str]) -> list[str]:
    """Sorted, unique names of the firing alerts in `payload` that call for a retraining."""
    names = set()
    for alert in payload.get("alerts") or []:
        if not isinstance(alert, dict):
            continue
        status = alert.get("status", payload.get("status"))
        name = (alert.get("labels") or {}).get("alertname")
        if status == "firing" and name in alerts:
            names.add(name)
    return sorted(names)


def _send_dispatch(request: urllib.request.Request) -> int:
    with urllib.request.urlopen(request, timeout=DISPATCH_TIMEOUT_SECONDS) as response:
        return response.status


def maybe_dispatch_retrain(
    log_dir: Path,
    payload: dict,
    config: RetrainConfig | None,
    now: float | None = None,
) -> bool:
    """Start the retraining workflow if the payload calls for it. Never raises.

    Returns True only when GitHub accepted a new dispatch event.
    """
    if config is None:
        return False
    names = retrain_alertnames(payload, config.alerts)
    if not names:
        return False

    now = time.time() if now is None else now
    marker = log_dir / LAST_DISPATCH_FILE
    # One at a time, so two alert notifications cannot both pass the cooldown check
    with _dispatch_lock:
        try:
            last = float(marker.read_text().strip())
        except OSError, ValueError:
            last = None
        if last is not None and now - last < config.cooldown_seconds:
            logger.info(
                "Retraining for %s skipped: last one was requested %.0f s ago",
                names,
                now - last,
            )
            return False

        # workflow_dispatch inputs must be strings; workflow 5 shows this as the reason
        received_at = datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds")
        body = {
            "ref": config.ref,
            "inputs": {"reason": f"alert: {', '.join(names)} ({received_at})"},
        }
        request = urllib.request.Request(
            config.dispatch_url,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {config.token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method="POST",
        )
        try:
            status = _send_dispatch(request)
        except (urllib.error.URLError, OSError) as exc:
            logger.error("Could not start the retraining for %s: %s", names, exc)
            return False
        if not 200 <= status < 300:
            logger.error("GitHub answered %s to the retraining dispatch", status)
            return False

        logger.warning("Retraining requested on GitHub for %s", names)
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(now))
        except OSError as exc:
            logger.error("Could not record the retraining time in %s: %s", marker, exc)
        return True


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


def make_handler(
    log_dir: Path, retrain: RetrainConfig | None = None
) -> type[BaseHTTPRequestHandler]:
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
            if retrain is not None:
                # After the reply and off this thread: GitHub being slow must not hold up Alertmanager
                threading.Thread(
                    target=maybe_dispatch_retrain,
                    args=(log_dir, payload, retrain),
                    daemon=True,
                ).start()

        def log_message(self, format: str, *args) -> None:
            logger.debug("%s - %s", self.address_string(), format % args)

    return AlertHandler


def make_server(
    log_dir: str | Path,
    host: str,
    port: int,
    retrain: RetrainConfig | None = None,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(Path(log_dir), retrain))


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

    retrain = RetrainConfig.from_env()
    server = make_server(args.log_dir, args.host, args.port, retrain)
    logger.info("Receiving alerts on :%d%s -> %s", args.port, ALERT_PATH, args.log_dir)
    if retrain:
        logger.info(
            "Retraining trigger on for %s -> %s on %s (cooldown %d s)",
            sorted(retrain.alerts),
            retrain.workflow,
            retrain.ref,
            retrain.cooldown_seconds,
        )
    else:
        logger.info(
            "Retraining trigger off (RETRAIN_DISPATCH_TOKEN/GITHUB_REPOSITORY unset)"
        )
    server.serve_forever()


if __name__ == "__main__":
    main()
