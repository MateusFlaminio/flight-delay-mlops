"""Evaluation rounds from the live ground-truth labels posted to ``POST /labels``.

The API copies every label request to labels-YYYY-MM-DD.jsonl in REQUEST_LOG_DIR
(serving/request_log.log_labels), next to the per-flight request logs. A label
request names the ``request_id`` of a /classify batch, and ``labels[i]`` is the
class of the flight at ``row_index`` i of that batch. So labels are matched to
predictions exactly on (request_id, row_index), with no key collisions.

The batch logs (``active_labels.jsonl``, ``ready/labels_*.jsonl`` on VM2) have the
same request_id / mode / labels fields, so they can be loaded too, for backfills.

Flow (evaluate_live_round does all of it):
    load_live_labels(path)
        -> one row per labelled live flight: request_id, row_index, y_true
    load_predictions_for_requests(log_dir, request_ids, since=..., until=...)
        -> the logged live predictions of those requests only; the request logs are
           streamed line by line, so the GBs of (mostly sandbox) logs never sit in memory
    join_live_labels(predictions, labels, round_id, model_version=...)
        -> rows ready for evaluation.evaluate_joined_round, plus the label count
"""

import json
import logging
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.monitoring.evaluation import (
    LABELS,
    _filter_live_rows,
    _format_model_version,
    evaluate_joined_round,
    write_parquet_atomic,
)

logger = logging.getLogger(__name__)

LABELS_GLOB = "labels-*.jsonl"
REQUEST_LOGS_GLOB = "requests-*.jsonl"
DEFAULT_LOOKBACK_DAYS = 7
JOIN_COLUMNS = ["request_id", "row_index"]
# The API logs json.dumps(...) with request_id first: '{"request_id": "<id>", ...'
_REQUEST_ID_PREFIX = '{"request_id": '
_decoder = json.JSONDecoder()


def labels_file_for(log_dir: str | Path, day: date) -> Path:
    """The file the API writes the labels received on ``day`` (UTC) to."""
    return Path(log_dir) / f"labels-{day.isoformat()}.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSON lines, skipping blank or malformed ones (a log can end mid-line)."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed line %d in %s", number, path)
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def load_live_labels(path: str | Path) -> pd.DataFrame:
    """Load live labels from one .jsonl file, or every labels-*.jsonl in a directory.

    Sandbox requests are dropped (rows without a mode count as live). If a request
    was labelled more than once, its last post wins. Returns one row per flight:
    request_id, row_index, y_true, received_at (empty frame if there are none).
    """
    source = Path(path)
    files = sorted(source.glob(LABELS_GLOB)) if source.is_dir() else [source]
    if not files:
        raise FileNotFoundError(f"No label files found in {source}")

    columns = [*JOIN_COLUMNS, "y_true", "received_at"]
    posts = pd.DataFrame([row for f in files for row in _read_jsonl(f)])
    if posts.empty or not {"request_id", "labels"} <= set(posts.columns):
        return pd.DataFrame(columns=columns)

    posts = _filter_live_rows(posts)
    posts = posts[posts["labels"].map(lambda value: isinstance(value, list))]
    if "received_at" not in posts.columns:
        posts["received_at"] = None
    posts["received_at"] = pd.to_datetime(
        posts["received_at"], utc=True, errors="coerce"
    )
    posts = (
        posts.reset_index(drop=True)
        .reset_index(names="_order")  # file order breaks received_at ties
        .sort_values(["received_at", "_order"], na_position="first")
        .drop_duplicates("request_id", keep="last")
    )
    if posts.empty:
        return pd.DataFrame(columns=columns)

    flights = posts[["request_id", "received_at", "labels"]].copy()
    flights["row_index"] = flights["labels"].map(
        lambda labels: list(range(len(labels)))
    )
    flights = flights.explode(["labels", "row_index"], ignore_index=True)
    flights = flights.rename(columns={"labels": "y_true"}).dropna(subset=["y_true"])
    flights = flights[flights["y_true"].isin(LABELS)]
    flights["request_id"] = flights["request_id"].astype(str)
    flights["row_index"] = flights["row_index"].astype(int)
    return flights[columns].sort_values(JOIN_COLUMNS).reset_index(drop=True)


def _log_file_date(path: Path) -> date | None:
    try:
        return date.fromisoformat(path.stem.removeprefix("requests-"))
    except ValueError:
        return None


def _request_id_of(line: str) -> str | None:
    """Cheap request_id read without parsing the whole line (None if unsure)."""
    if not line.startswith(_REQUEST_ID_PREFIX):
        return None
    try:
        value, _ = _decoder.raw_decode(line, len(_REQUEST_ID_PREFIX))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, str) else None


def load_predictions_for_requests(
    log_dir: str | Path,
    request_ids: Iterable[str],
    *,
    since: date | None = None,
    until: date | None = None,
) -> pd.DataFrame:
    """Stream requests-*.jsonl and keep the live rows of the given requests only.

    ``since`` / ``until`` (inclusive) restrict the files by the UTC date in their
    name; files whose name has no date are always read. A flight logged twice
    (same request_id and row_index) keeps its latest prediction.
    """
    wanted = {str(request_id) for request_id in request_ids}
    paths = sorted(Path(log_dir).glob(REQUEST_LOGS_GLOB))
    if not paths:
        raise FileNotFoundError(f"No request logs found in {log_dir}")

    rows: list[dict] = []
    for path in paths:
        file_date = _log_file_date(path)
        if file_date is not None and (
            (since is not None and file_date < since)
            or (until is not None and file_date > until)
        ):
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                request_id = _request_id_of(line)
                if request_id is not None and request_id not in wanted:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    not isinstance(row, dict)
                    or str(row.get("request_id")) not in wanted
                ):
                    continue
                mode = str(row.get("mode") or "live").strip().lower()
                if mode == "live":
                    rows.append(row)

    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions
    predictions["request_id"] = predictions["request_id"].astype(str)
    predictions["row_index"] = pd.to_numeric(predictions["row_index"]).astype(int)
    predictions["_received"] = pd.to_datetime(
        predictions.get("received_at"), utc=True, errors="coerce"
    )
    predictions = (
        predictions.sort_values("_received", kind="stable", na_position="first")
        .drop_duplicates(JOIN_COLUMNS, keep="last")
        .drop(columns="_received")
    )
    return predictions.reset_index(drop=True)


def join_live_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    round_id,
    *,
    model_version: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Match labels to predictions on (request_id, row_index).

    Returns the joined rows (columns as evaluation.join_predictions_with_ground_truth:
    round_id, model_version, request_id, row_index, y_true, y_pred, then the logged
    fields) and the number of labels they are scored against, for label_coverage.

    With ``model_version``, only that version's flights are scored, and the labels of
    requests another version served leave the count too: they are not join failures.
    """
    n_labels = len(labels)
    if predictions.empty or labels.empty:
        return pd.DataFrame(), n_labels

    preds = predictions.copy()
    preds["model_version"] = preds["model_version"].map(_format_model_version)
    if model_version is not None:
        wanted = _format_model_version(model_version)
        other = set(preds.loc[preds["model_version"] != wanted, "request_id"])
        ours = set(preds.loc[preds["model_version"] == wanted, "request_id"])
        n_labels -= int(labels["request_id"].isin(other - ours).sum())
        preds = preds[preds["model_version"] == wanted]

    joined = preds.merge(
        labels[[*JOIN_COLUMNS, "y_true"]],
        on=JOIN_COLUMNS,
        how="inner",
        validate="one_to_one",
    ).rename(columns={"prediction": "y_pred"})
    joined["round_id"] = str(round_id)
    core = ["round_id", "model_version", *JOIN_COLUMNS, "y_true", "y_pred"]
    extra = [c for c in joined.columns if c not in core]
    return joined[core + extra], n_labels


def evaluate_live_round(
    labels_path: str | Path,
    log_dir: str | Path,
    round_id,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    model_version: str | None = None,
    metrics_path: str | Path | None = None,
    joined_path: str | Path | None = None,
    **evaluate_kwargs,
) -> dict[str, str] | None:
    """Score one round of live labels. Returns {model_version: run_id}, or None
    when there are no live labels to score (nothing is logged or written then).

    The request logs read are those from ``lookback_days`` before the first label
    arrived up to the day the last one arrived.
    """
    if lookback_days < 0:
        raise ValueError("lookback_days must not be negative")
    labels = load_live_labels(labels_path)
    if labels.empty:
        return None

    received = labels["received_at"].dropna()
    since = until = None
    if not received.empty:
        since = received.min().date() - timedelta(days=lookback_days)
        until = received.max().date()
    predictions = load_predictions_for_requests(
        log_dir, labels["request_id"].unique(), since=since, until=until
    )
    joined, n_labels = join_live_labels(
        predictions, labels, round_id, model_version=model_version
    )
    if joined.empty:
        if model_version is not None and n_labels == 0:
            logger.info("No labels for model version %s in this round", model_version)
            return None
        raise ValueError(f"No logged prediction matched a label in round {round_id}")

    if joined_path is not None:
        write_parquet_atomic(joined, joined_path)
    return evaluate_joined_round(
        joined,
        round_id,
        n_labels=n_labels,
        metrics_path=metrics_path,
        **evaluate_kwargs,
    )
