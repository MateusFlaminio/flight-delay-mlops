"""Historical performance of the deployed model, per round, once delayed labels arrive.

The API logs every flight it classifies (serving/request_log.py -> requests-YYYY-MM-DD.jsonl in REQUEST_LOG_DIR).
The ground-truth labels for a round are released after predictions are done.
This module matches the two and scores the model on the live flights it actually served.

Flow for one round (evaluate_round does all of it):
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
    log_round_metrics(metrics, round_id, model_version)
        -> one MLflow run per model version that served the round, in the
           "production_monitoring" experiment, tagged with round_id and
           model_version; the confusion matrix is saved as a JSON artifact.
           label_coverage (share of released labels that were scored) is
           logged too: a low value means the join is broken, not the model.

Usage, after a round's labels are ingested:
    python -m src.monitoring.evaluation --round-id 3 --labels <labels.parquet|csv>
        [--log-dir request_logs] [--label-column ARR_DELAY_CLASS]
MLFLOW_TRACKING_URI decides where the runs go.
"""

import argparse
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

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


def log_round_metrics(metrics: dict, round_id: str, model_version: str) -> str:
    """Log one round's metrics to MLflow as its own run and return the run ID."""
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
) -> None:
    """Atomically write round metrics as strict JSON for external consumers (e.g. Prometheus exporter)."""

    def safe(v: Any) -> Any:
        return None if isinstance(v, float) and math.isnan(v) else v

    payload = {
        "round_id": str(round_id),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "label_coverage": safe(label_coverage),
        "models": {
            version: {"run_id": run_ids[version], **{k: safe(v) for k, v in m.items()}}
            for version, m in metrics_by_version.items()
        },
    }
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
) -> dict[str, str]:
    """Join, score, and log one round (one MLflow run per model version).

    Optionally writes summary metrics as JSON (metrics_path) and joined rows as
    Parquet (joined_path), both atomically. Returns {model_version: run_id}.
    """
    joined = join_predictions_with_ground_truth(
        predictions, ground_truth, round_id, label_column, live_only=live_only
    )
    if joined.empty:
        raise ValueError(f"No logged prediction matched a label in round {round_id}")

    # Atomically write the joined predictions and ground truth as a Parquet file
    if joined_path is not None:
        target = Path(joined_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        joined.to_parquet(tmp, index=False)
        os.replace(tmp, target)

    # Share of released labels we could score; a low value means the join is broken
    label_coverage = len(joined) / len(ground_truth)

    run_ids, metrics_by_version = {}, {}

    for version, rows in joined.groupby("model_version"):
        metrics = compute_round_metrics(rows["y_true"], rows["y_pred"])
        metrics["label_coverage"] = label_coverage
        metrics_by_version[version] = metrics
        run_ids[version] = log_round_metrics(metrics, round_id, version)

    if metrics_path is not None:
        write_round_metrics(
            metrics_path, round_id, label_coverage, metrics_by_version, run_ids
        )
    return run_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the API's logged predictions against one round of delayed labels"
    )
    parser.add_argument("--round-id", required=True, help="Round ID to evaluate")
    parser.add_argument(
        "--labels",
        required=True,
        type=Path,
        help=".parquet or .csv file with the delayed labels for this round",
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

    args = parser.parse_args()

    run_ids = evaluate_round(
        load_request_logs(args.log_dir),
        _read_labels_file(args.labels),
        args.round_id,
        args.label_column,
        metrics_path=args.output_metrics,
        joined_path=args.output_joined,
    )

    for version, run_id in run_ids.items():
        print(f"Round {args.round_id}, model version {version}: logged run {run_id}")


if __name__ == "__main__":
    main()
