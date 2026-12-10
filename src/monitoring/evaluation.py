"""Historical performance of the deployed model, per round, once delayed labels arrive.

The API logs every flight it classifies (serving/request_log.py -> requests-YYYY-MM-DD.jsonl in REQUEST_LOG_DIR).
The ground-truth labels for a round are released after predictions are done.
This module matches the two and scores the model on the live flights it actually served.

Flow for one round (evaluate_round does all of it; evaluate_joined_round does
everything after the join, for label sources that are already matched to predictions):
    load_request_logs(log_dir)
        -> every logged live prediction, one row per flight
    join_predictions_with_ground_truth(predictions, ground_truth, round_id)
        -> one row per flight with y_true and y_pred, matched on JOIN_KEYS
           (date, carrier, origin, destination, scheduled departure).
           Sandbox rows are excluded by default; a flight served twice keeps
           its latest prediction; flights whose keys collide with different
           labels are dropped.
    compute_round_metrics(y_true, y_pred)
        -> Macro-F1 (main score), accuracy, per-class F1, class counts and the
           confusion matrix over on_time / moderate_delay / severe_delay
    compute_subgroup_metrics(joined, min_samples)
        -> the same scores per airline (OP_UNIQUE_CARRIER) and per origin
           airport (ORIGIN), plus macro and per-class recall; groups smaller than
           min_samples are skipped because their scores are too noisy
    log_round_metrics(metrics, round_id, model_version, subgroups)
        -> one MLflow run per model version that served the round, in the
           "production_monitoring" experiment, tagged with round_id and
           model_version; the confusion matrix and the subgroup table are
           saved as JSON artifacts, and the worst subgroup Macro-F1 per group
           type is logged as a metric.
           label_coverage (share of released labels that were scored) is
           logged too: a low value means the join is broken, not the model.

Usage, after a round's labels are ingested:
    python -m src.monitoring.evaluation --round-id 3 --labels <labels.parquet|csv>
        [--log-dir request_logs] [--label-column ARR_DELAY_CLASS]
        [--output-metrics metrics.json] [--min-subgroup-samples 30]

Usage for the live labels posted to POST /labels (src/monitoring/delayed_labels.py),
matched on (request_id, row_index) instead of the flight keys:
    python -m src.monitoring.evaluation --live-labels <dir|file.jsonl>
        [--date YYYY-MM-DD] [--round-id ID] [--model-version N] [--lookback-days 7]
        [--log-dir request_logs] [--output-metrics rounds/round_<date>.json]
With a directory, the round scores labels-<date>.jsonl (default: yesterday, UTC) and
round_id defaults to the date. A file (e.g. a batch log from VM2 ready/ or VM1
data/joined/) is a backfill; round_id is then required. No live labels -> exit 0.
monitoring-jobs runs the directory form daily on VM2.
MLFLOW_TRACKING_URI decides where the runs go.
"""

import argparse
import json
import math
import os
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from src.data.preprocess import TARGET_COLUMN, parse_flight_dates

CLASS_NAMES = {1: "on_time", 2: "moderate_delay", 3: "severe_delay"}
LABELS = list(CLASS_NAMES.values())  # ["on_time", "moderate_delay", "severe_delay"]
MONITORING_EXPERIMENT_NAME = "production_monitoring"

# Flight identity shared by the request log and the label files (no flight number exists)
JOIN_KEYS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
]

# Subgroups monitored for localized degradation: group_type -> column in the joined rows.
# The keys are what a metrics exporter publishes as the group_type label.
SUBGROUP_COLUMNS = {"airline": "OP_UNIQUE_CARRIER", "origin": "ORIGIN"}
# Below this many labelled flights a group's scores are too noisy to act on (the same
# floor as compare.py and the SubgroupF1Gap alert)
DEFAULT_MIN_SUBGROUP_SAMPLES = 200


def _filter_live_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep live traffic and legacy rows without a mode column; drop sandbox traffic."""
    if "mode" not in df.columns or df.empty:
        return df
    mode = df["mode"].astype("string").str.strip().str.lower()
    return df[mode.isna() | (mode == "live")].reset_index(drop=True)


def _format_model_version(value: Any) -> str:
    """Normalize model_version values without turning mixed int/None into '3.0'."""
    if value is None or pd.isna(value):
        return "unknown"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else str(value)
    text = str(value).strip()
    return text or "unknown"


def _read_labels_file(path: str | Path) -> pd.DataFrame:
    """Read a delayed-labels file (.parquet or .csv)."""
    labels_path = Path(path)
    suffix = labels_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(labels_path)
    if suffix == ".csv":
        return pd.read_csv(labels_path)
    raise ValueError(
        f"Unsupported labels file format {suffix!r} for {labels_path}; "
        "expected '.parquet' or '.csv'"
    )


def compute_round_metrics(y_true, y_pred) -> dict:
    """Compute Macro-F1, accuracy, per-class F1, class counts, and confusion matrix.

    A class with no true or predicted samples gets NaN and is left out of the
    Macro-F1 average so rounds without severe delays are not penalized.
    Predicting a class that never occurred still scores 0.0 for that class.
    """
    y_true = pd.Series(y_true, name="y_true").reset_index(drop=True)
    y_pred = pd.Series(y_pred, name="y_pred").reset_index(drop=True)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have the same length, got {len(y_true)} and {len(y_pred)}"
        )
    if y_true.empty:
        raise ValueError("y_true is empty")

    per_class_f1 = f1_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=np.nan
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_samples": len(y_true),
        "f1_macro": float(
            f1_score(
                y_true, y_pred, labels=LABELS, average="macro", zero_division=np.nan
            )
        ),
        **{
            f"f1_{label}": float(score)
            for label, score in zip(LABELS, per_class_f1, strict=True)
        },
        **{f"n_{label}": int((y_true == label).sum()) for label in LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def compute_subgroup_metrics(
    joined: pd.DataFrame, *, min_samples: int = DEFAULT_MIN_SUBGROUP_SAMPLES
) -> list[dict]:
    """Score each airline and origin airport with at least ``min_samples`` flights.

    ``joined`` needs ``y_true``, ``y_pred`` and the SUBGROUP_COLUMNS. Returns one
    record per group, sorted by (group_type, group_value):
        {"group_type", "group_value", "n_samples", "f1_macro", "accuracy",
         "recall_macro", "recall": {class: recall}}
    Keys match the Prometheus labels/metrics a future exporter publishes
    (flight_subgroup_*{group_type, group_value}); recall_macro is the scalar
    recall dashboard 3 shows, the per-class dict is kept for detailed analysis.
    Macro-F1 follows compute_round_metrics (absent classes are excluded); the
    recall of a class with no true flights in the group is NaN and is left out
    of recall_macro.
    """
    if min_samples < 1:
        raise ValueError("min_samples must be at least one")

    records: list[dict] = []
    for group_type, column in SUBGROUP_COLUMNS.items():
        if column not in joined.columns:
            raise ValueError(f"Missing subgroup column {column!r}")
        for group, rows in joined.groupby(column, sort=True):
            if len(rows) < min_samples:
                continue
            metrics = compute_round_metrics(rows["y_true"], rows["y_pred"])
            recall_args = {"labels": LABELS, "zero_division": np.nan}
            recall = recall_score(
                rows["y_true"], rows["y_pred"], average=None, **recall_args
            )
            recall_macro = recall_score(
                rows["y_true"], rows["y_pred"], average="macro", **recall_args
            )
            records.append(
                {
                    "group_type": group_type,
                    "group_value": str(group),
                    "n_samples": metrics["n_samples"],
                    "f1_macro": metrics["f1_macro"],
                    "accuracy": metrics["accuracy"],
                    "recall_macro": float(recall_macro),
                    "recall": {
                        label: float(value)
                        for label, value in zip(LABELS, recall, strict=True)
                    },
                }
            )
    return records


def _subgroup_summary(subgroups: list[dict]) -> dict[str, float]:
    """Number of scored groups and worst Macro-F1 per group type (for MLflow)."""
    summary: dict[str, float] = {}
    for group_type in SUBGROUP_COLUMNS:
        scores = [s["f1_macro"] for s in subgroups if s["group_type"] == group_type]
        summary[f"subgroup_{group_type}_count"] = len(scores)
        valid = [score for score in scores if not math.isnan(score)]
        if valid:
            summary[f"subgroup_{group_type}_f1_macro_min"] = min(valid)
    return summary


def _json_safe(value: Any) -> Any:
    """Recursively make values strict-JSON safe.

    NaN and +/-inf become None (json.dumps(allow_nan=False) rejects them) and
    NumPy scalars become plain Python numbers.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def log_round_metrics(
    metrics: dict,
    round_id: str,
    model_version: str,
    subgroups: list[dict] | None = None,
) -> str:
    """Log one round's metrics to MLflow as its own run and return the run ID.

    When ``subgroups`` is given, the full table is saved as a JSON artifact and
    the subgroup count and worst Macro-F1 per group type are logged as metrics.
    """
    mlflow.set_experiment(MONITORING_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"round_{round_id}") as run:
        mlflow.set_tags(
            {"round_id": str(round_id), "model_version": str(model_version)}
        )
        numeric = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not math.isnan(value)
        }
        if subgroups is not None:
            numeric.update(_subgroup_summary(subgroups))
            mlflow.log_dict(
                {"subgroups": _json_safe(subgroups)},
                f"subgroups_round_{round_id}.json",
            )
        mlflow.log_metrics(numeric)
        mlflow.log_dict(
            {"labels": LABELS, "confusion_matrix": metrics["confusion_matrix"]},
            f"confusion_matrix_round_{round_id}.json",
        )
        return run.info.run_id


def write_round_metrics(
    path: str | Path,
    round_id: str,
    label_coverage: float,
    metrics_by_version: dict[str, dict],
    run_ids: dict[str, str],
    subgroups_by_version: dict[str, list[dict]] | None = None,
    min_subgroup_samples: int | None = None,
) -> None:
    """Atomically write round metrics as strict JSON for external consumers (e.g. Prometheus exporter).

    Each model entry gets a ``subgroups`` list (see compute_subgroup_metrics)
    when ``subgroups_by_version`` is given; NaN values become null.
    """
    subgroups_by_version = subgroups_by_version or {}
    payload = {
        "round_id": str(round_id),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "label_coverage": label_coverage,
        "subgroup_min_samples": min_subgroup_samples,
        "models": {
            version: {
                "run_id": run_ids[version],
                **m,
                **(
                    {"subgroups": subgroups_by_version[version]}
                    if version in subgroups_by_version
                    else {}
                ),
            }
            for version, m in metrics_by_version.items()
        },
    }
    payload = _json_safe(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, target)


def load_request_logs(log_dir: str | Path, *, live_only: bool = True) -> pd.DataFrame:
    """Load all requests-*.jsonl files written by the API (one row per classified flight)."""
    paths = sorted(Path(log_dir).glob("requests-*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No request logs found in {log_dir}")
    # An empty file would add a 0-column frame (same rule as drift_detection)
    paths = [p for p in paths if p.stat().st_size > 0]
    if not paths:
        raise ValueError(f"Request logs in {log_dir} are empty")

    # convert_dates=False prevents pandas from parsing CRS_DEP_TIME (e.g. 900) as a timestamp
    logs = pd.concat(
        (pd.read_json(p, lines=True, dtype=False, convert_dates=False) for p in paths),
        ignore_index=True,
    )
    return _filter_live_rows(logs) if live_only else logs


def _with_normalized_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize join key formats across sources; drop rows with missing or invalid keys."""
    missing = [col for col in JOIN_KEYS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for join: {missing}")
    out = df.copy()
    # "2026-01-05" (API) and "1/5/2026 12:00:00 AM" (raw BTS) must match; invalid -> NaT
    out["FL_DATE"] = parse_flight_dates(out["FL_DATE"], errors="coerce").to_numpy()
    for col in ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]:
        # "string" dtype keeps missing as <NA> instead of turning it into "NAN"
        text = out[col].astype("string").str.strip().str.upper()
        out[col] = text.mask(text == "")  # empty string counts as missing
    out["CRS_DEP_TIME"] = pd.to_numeric(out["CRS_DEP_TIME"], errors="coerce")

    out = out.dropna(subset=JOIN_KEYS)  # drop BEFORE the int cast
    out["CRS_DEP_TIME"] = out["CRS_DEP_TIME"].astype(int)
    return out


def _label_names(values: pd.Series) -> pd.Series:
    """Map numeric class codes (1, 2, 3) or label strings to canonical class names."""
    if pd.api.types.is_numeric_dtype(values):
        values = values.map(CLASS_NAMES)
    unknown = values.notna() & ~values.isin(LABELS)
    if unknown.any():
        raise ValueError(f"Unknown labels: {values[unknown].unique()}")
    return values


def join_predictions_with_ground_truth(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    round_id: str,
    label_column: str = TARGET_COLUMN,
    *,
    live_only: bool = True,
) -> pd.DataFrame:
    """Match logged predictions with ground-truth labels on JOIN_KEYS.

    Excludes sandbox rows when live_only=True, keeps the latest prediction per
    flight (by received_at), drops conflicting labels, and inner-joins on JOIN_KEYS.

    Returns columns: round_id, model_version, <JOIN_KEYS>, request_id, row_index, y_true, y_pred, ...
    """
    preds = _filter_live_rows(predictions) if live_only else predictions
    preds = _with_normalized_keys(preds)
    preds["received_at"] = pd.to_datetime(preds["received_at"], utc=True)
    preds = preds.sort_values("received_at").drop_duplicates(
        subset=JOIN_KEYS, keep="last"
    )

    truth = _with_normalized_keys(ground_truth)
    truth["y_true"] = _label_names(truth[label_column])
    truth = truth.dropna(subset=["y_true"])
    truth = truth.drop_duplicates([*JOIN_KEYS, "y_true"])  # exact repeats are harmless
    truth = truth.drop_duplicates(JOIN_KEYS, keep=False)  # conflicting ones are not

    joined = preds.merge(
        truth[[*JOIN_KEYS, "y_true"]], on=JOIN_KEYS, how="inner", validate="one_to_one"
    ).rename(columns={"prediction": "y_pred"})
    joined["round_id"] = round_id
    joined["model_version"] = joined["model_version"].map(_format_model_version)
    core = [
        "round_id",
        "model_version",
        *JOIN_KEYS,
        "request_id",
        "row_index",
        "y_true",
        "y_pred",
    ]
    extra = [c for c in joined.columns if c not in core]
    return joined[core + extra]


def evaluate_round(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    round_id,
    label_column: str = TARGET_COLUMN,
    *,
    metrics_path: str | Path | None = None,
    joined_path: str | Path | None = None,
    live_only: bool = True,
    min_subgroup_samples: int = DEFAULT_MIN_SUBGROUP_SAMPLES,
) -> dict[str, str]:
    """Join logged predictions with a labels file on JOIN_KEYS, then score the round.

    Optionally writes the joined rows as Parquet (joined_path) before scoring;
    see evaluate_joined_round for the rest. Returns {model_version: run_id}.
    """
    _check_min_subgroup_samples(min_subgroup_samples)  # before anything is written

    joined = join_predictions_with_ground_truth(
        predictions, ground_truth, round_id, label_column, live_only=live_only
    )
    if joined.empty:
        raise ValueError(f"No logged prediction matched a label in round {round_id}")

    if joined_path is not None:
        write_parquet_atomic(joined, joined_path)

    return evaluate_joined_round(
        joined,
        round_id,
        n_labels=len(ground_truth),
        metrics_path=metrics_path,
        min_subgroup_samples=min_subgroup_samples,
    )


def write_parquet_atomic(df: pd.DataFrame, path: str | Path) -> None:
    """Write ``df`` as Parquet via a temporary file, so readers never see half a file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def _check_min_subgroup_samples(min_subgroup_samples: int) -> None:
    if min_subgroup_samples < 1:
        raise ValueError("min_subgroup_samples must be at least one")


def evaluate_joined_round(
    joined: pd.DataFrame,
    round_id,
    *,
    n_labels: int,
    metrics_path: str | Path | None = None,
    min_subgroup_samples: int = DEFAULT_MIN_SUBGROUP_SAMPLES,
) -> dict[str, str]:
    """Score, log and export a round whose predictions are already matched to labels.

    ``joined`` needs y_true, y_pred (class names), model_version and the
    SUBGROUP_COLUMNS, whatever the label source (the JOIN_KEYS file join above,
    or labels received by request_id). ``n_labels`` is how many labels were
    released, so label_coverage = len(joined) / n_labels. Logs one MLflow run
    per model version and, if metrics_path is given, writes the summary JSON
    atomically. Returns {model_version: run_id}.
    """
    _check_min_subgroup_samples(min_subgroup_samples)
    if n_labels < 1:
        raise ValueError("n_labels must be at least one")
    if joined.empty:
        raise ValueError(f"No scored flights in round {round_id}")

    # Share of released labels we could score; a low value means the join is broken
    label_coverage = len(joined) / n_labels

    run_ids, metrics_by_version, subgroups_by_version = {}, {}, {}

    for version, rows in joined.groupby("model_version"):
        metrics = compute_round_metrics(rows["y_true"], rows["y_pred"])
        metrics["label_coverage"] = label_coverage
        subgroups = compute_subgroup_metrics(rows, min_samples=min_subgroup_samples)
        metrics_by_version[version] = metrics
        subgroups_by_version[version] = subgroups
        run_ids[version] = log_round_metrics(metrics, round_id, version, subgroups)

    if metrics_path is not None:
        write_round_metrics(
            metrics_path,
            round_id,
            label_coverage,
            metrics_by_version,
            run_ids,
            subgroups_by_version=subgroups_by_version,
            min_subgroup_samples=min_subgroup_samples,
        )
    return run_ids


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score the API's logged predictions against one round of delayed labels"
    )
    parser.add_argument(
        "--round-id",
        help="Round ID to evaluate (required with --labels and a --live-labels file; "
        "defaults to --date for a --live-labels directory)",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--labels",
        type=Path,
        help=".parquet or .csv file with the delayed labels for this round, "
        "matched on the flight keys",
    )
    source.add_argument(
        "--live-labels",
        type=Path,
        help="Labels posted to POST /labels: the REQUEST_LOG_DIR (reads "
        "labels-<date>.jsonl) or one .jsonl file; matched on request_id and row_index",
    )
    parser.add_argument(
        "--date",
        type=_parse_date,
        help="With a --live-labels directory: the UTC day whose labels are scored "
        "(default: yesterday)",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=7,
        help="With --live-labels: read request logs from this many days before the "
        "first label",
    )
    parser.add_argument(
        "--model-version",
        help="With --live-labels: score only the flights this model version served",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=os.getenv("REQUEST_LOG_DIR", "request_logs"),
        help="Directory with the API's request logs (requests-*.jsonl)",
    )
    parser.add_argument("--label-column", default=TARGET_COLUMN)
    parser.add_argument(
        "--output-metrics", type=Path, help="Write the round's metrics as JSON"
    )
    parser.add_argument(
        "--output-joined",
        type=Path,
        help="Write the joined predictions+labels as Parquet",
    )
    parser.add_argument(
        "--min-subgroup-samples",
        type=int,
        default=DEFAULT_MIN_SUBGROUP_SAMPLES,
        help="Minimum scored flights for an airline/origin subgroup to be reported",
    )
    return parser


def _run_live(args: argparse.Namespace, parser: argparse.ArgumentParser):
    from src.monitoring.delayed_labels import evaluate_live_round, labels_file_for

    labels_path = args.live_labels
    round_id = args.round_id
    if labels_path.is_dir():
        day = args.date or (datetime.now(UTC).date() - timedelta(days=1))
        labels_path = labels_file_for(labels_path, day)
        round_id = round_id or day.isoformat()
        if not labels_path.is_file():
            print(f"No labels file {labels_path}; nothing to evaluate")
            return None
    elif round_id is None:
        parser.error("--round-id is required with a --live-labels file")

    run_ids = evaluate_live_round(
        labels_path,
        args.log_dir,
        round_id,
        lookback_days=args.lookback_days,
        model_version=args.model_version,
        metrics_path=args.output_metrics,
        joined_path=args.output_joined,
        min_subgroup_samples=args.min_subgroup_samples,
    )
    if run_ids is None:
        print(f"No live labels to score in {labels_path}")
    return round_id, run_ids


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _check_min_subgroup_samples(args.min_subgroup_samples)

    if args.live_labels is not None:
        result = _run_live(args, parser)
        if result is None or result[1] is None:
            return
        round_id, run_ids = result
    else:
        if args.round_id is None:
            parser.error("--round-id is required with --labels")
        round_id = args.round_id
        run_ids = evaluate_round(
            load_request_logs(args.log_dir),
            _read_labels_file(args.labels),
            round_id,
            args.label_column,
            metrics_path=args.output_metrics,
            joined_path=args.output_joined,
            min_subgroup_samples=args.min_subgroup_samples,
        )

    for version, run_id in run_ids.items():
        print(f"Round {round_id}, model version {version}: logged run {run_id}")


if __name__ == "__main__":
    main()
