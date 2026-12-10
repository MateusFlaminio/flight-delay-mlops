"""Append-only request log: one JSON line per flight the API classified.

Files are named requests-YYYY-MM-DD.jsonl (UTC date) inside REQUEST_LOG_DIR.
Read them with pandas: pd.read_json(path, lines=True).

Each line has:
    request_id     uuid shared by every flight of the same batch
    row_index      position of the flight in the batch
    received_at    UTC ISO-8601 time the batch was served
    model_uri      e.g. models:/flight_delay_model@production
    model_version  MLflow version behind that alias (null if unknown)
    mode           "live" or "sandbox"
    <the 10 input fields of FlightRecord>
    prediction     on_time | moderate_delay | severe_delay

Ground-truth labels from POST /labels go to labels-YYYY-MM-DD.jsonl in the same folder
(UTC date they were received), one line per label request:
    request_id     the request_id of the /classify batch they label
    received_at    UTC ISO-8601 time the labels arrived
    mode           "live" or "sandbox"
    labels         list of classes, in the order of the batch (labels[i] <-> row_index i)
src/monitoring/delayed_labels.py matches them to the request log for evaluation rounds.
"""

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("serving")

DEFAULT_LOG_DIR = "request_logs"

_lock = threading.Lock()


def log_dir() -> Path:
    return Path(os.getenv("REQUEST_LOG_DIR") or DEFAULT_LOG_DIR)


def log_batch(
    request_id: str,
    received_at: datetime,
    model_uri: str,
    model_version: str | None,
    mode: Literal["live", "sandbox"],
    records: list[dict[str, Any]],
    predictions: list[str],
) -> None:
    """Append one line per flight. Never raises: a logging problem must not break serving."""
    if not records:
        return

    try:
        lines = [
            json.dumps(
                {
                    "request_id": request_id,
                    "row_index": index,
                    "received_at": received_at.isoformat(),
                    "model_uri": model_uri,
                    "model_version": model_version,
                    "mode": mode,
                    **record,
                    "prediction": prediction,
                },
                default=str,  # fallback: unknown types are logged as strings
            )
            for index, (record, prediction) in enumerate(
                zip(records, predictions, strict=True)
            )
        ]
        directory = log_dir()
        path = directory / f"requests-{received_at:%Y-%m-%d}.jsonl"
        with _lock:
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
    except Exception:
        logger.exception("Could not write request log")


def log_labels(
    request_id: str,
    received_at: datetime,
    mode: Literal["live", "sandbox"],
    labels: list[str],
) -> None:
    """Append one line per label request. Never raises (the batch log is authoritative)."""
    try:
        line = json.dumps(
            {
                "request_id": request_id,
                "received_at": received_at.isoformat(),
                "mode": mode,
                "labels": list(labels),
            },
            default=str,
        )
        directory = log_dir()
        path = directory / f"labels-{received_at:%Y-%m-%d}.jsonl"
        with _lock:
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except Exception:
        logger.exception("Could not write labels log")
