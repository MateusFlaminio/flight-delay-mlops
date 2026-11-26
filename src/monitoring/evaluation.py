"""Historical performance of the deployed model, per round, once delayed labels arrive.

The API logs every flight it classifies (serving/request_log.py -> requests-YYYY-MM-DD.jsonl in REQUEST_LOG_DIR)
The ground-truth labels for a round are released after predictions are done
This module matches the two and scores the model on the flights it actually served

Flow for one round (evaluate_round does all of it):
    load_request_logs(log_dir)
        -> every logged prediction, one row per flight
    join_predictions_with_ground_truth(predictions, ground_truth, round_id)
        -> one row per flight with y_true and y_pred, matched on JOIN_KEYS
           (date, carrier, origin, destination, scheduled departure).
           A flight served twice keeps its latest prediction; flights whose
           keys collide with different labels are dropped.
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

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data.preprocess import parse_flight_dates
from src.models.train import CLASS_NAMES, TARGET_COLUMN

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


def compute_round_metrics(y_true, y_pred) -> dict:
    """
    Macro-F1, accuracy, per-class F1, class counts and the confusion matrix for the round in question

    Class with no true or predicted samples will get Nan, left out in the macro F1 calculation -> round without severe delays is not penalized
    Predicting a class that never occurred still scores 0 for it
    """
    y_true = pd.Series(y_true, name="y_true").reset_index(
        drop=True
    )  # reset index to avoid misalignment with y_pred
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
        **{f"f1_{label}": float(score) for label, score in zip(LABELS, per_class_f1)},
        **{f"n_{label}": int((y_true == label).sum()) for label in LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def log_round_metrics(metrics: dict, round_id: str, model_version: str) -> str:
    """
    Log round's metrics to MLflow as its own run. Return run id
    (for one round, we log one run, with metrics and params)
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
        mlflow.log_metrics(numeric)
        mlflow.log_dict(
            {"labels": LABELS, "confusion_matrix": metrics["confusion_matrix"]},
            f"confusion_matrix_round_{round_id}.json",
        )
        return run.info.run_id


def write_round_metrics(
    path: str,
    round_id: str,
    label_coverage: float,
    metrics_by_version: dict[str, dict],
    run_ids: dict[str, str],
) -> None:
    """
    Round metrics as JSON for consumers outside MLflow (Prometheus exporter, alerts)
    """

    def safe(v):  # Nan if JSON is not valid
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))


def load_request_logs(log_dir: str) -> pd.DataFrame:
    """
    All requests-*.jsonl files written by the API (one row per classified flight)
    """
    paths = sorted(Path(log_dir).glob("requests-*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No request logs found in {log_dir}")

    # convert_dates = False: pandas would parse any column ending with "_time", CRS_DEP_TIME(900) would become 1970-01-01 00:15:00, which is wrong. We want to keep it as an int
    return pd.concat(
        (pd.read_json(p, lines=True, dtype=False, convert_dates=False) for p in paths),
        ignore_index=True,
    )


def _with_normalized_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same flight -> same key values, whatever format each source used.
    Rows with a missing or invalid key are dropped: they can't be matched reliably.
    """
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
    """
    Class codes (1, 2, 3) or names -> class names (missing labels become NaN)
    """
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
) -> pd.DataFrame:
    """
    match each logged prediction with its ground truth label, based on the unique identifier of the sample
    keeps latest prediction per flight (by received_at timestamp), drops conflicting labels, inner joins on JOIN_KEYS

    returns: round_id, model_version, <keys>, request_id, row_index, y_true, y_pred.
    """

    preds = _with_normalized_keys(predictions)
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
    joined["model_version"] = joined["model_version"].fillna("unknown").astype(str)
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
    metrics_path: Path
    | None = None,  # this is to either write the metrics to a JSON file for external consumers or not
    joined_path: Path
    | None = None,  # this is to either write the joined predictions and ground truth to a parquet file for external consumers or not
) -> dict[str, str]:
    """
    Join, score and log one round. One MLflow run per model version that served predictions.
    Optionally writes the metrics as JSON (metrics_path) and the joined rows as Parquet (joined_path).
    Return a dict of {model_version: run_id}
    """
    joined = join_predictions_with_ground_truth(
        predictions, ground_truth, round_id, label_column
    )
    if joined.empty:
        raise ValueError(f"No logged prediction matched a label in round {round_id}")

    # if we have a joined_path, we write the joined predictions and ground truth to a CSV file for external consumers
    if joined_path is not None:
        Path(joined_path).parent.mkdir(parents=True, exist_ok=True)
        joined.to_parquet(joined_path, index=False)

    # share of released labels we could score; a low value means the join is broken
    label_coverage = len(joined) / len(ground_truth)

    # metrics_by_version: model_version -> metrics dictionary
    # useful to have this dictionary to write the metrics to a JSON file for external consumers
    run_ids, metrics_by_version = {}, {}

    for version, rows in joined.groupby("model_version"):
        metrics = compute_round_metrics(rows["y_true"], rows["y_pred"])
        metrics["label_coverage"] = label_coverage
        metrics_by_version[version] = metrics
        run_ids[version] = log_round_metrics(metrics, round_id, version)

    # if metrics_path is provided, we write the metrics to a JSON file for external consumers
    # different from joined_path, which is the joined predictions and ground truth,
    # this is only for the metrics, which is a summary of the performance of the model for this round
    if metrics_path is not None:
        write_round_metrics(
            metrics_path, round_id, label_coverage, metrics_by_version, run_ids
        )
    return run_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the API's loggged predictions against one round of delayed lables"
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

    # writting the metrics and joined predictions
    parser.add_argument(
        "--output-metrics", type=Path, help="Write the round's metrics as JSON"
    )
    parser.add_argument(
        "--output-joined",
        type=Path,
        help="Write the joined predictions+labels as Parquet",
    )

    args = parser.parse_args()

    read = pd.read_parquet if args.labels.suffix == ".parquet" else pd.read_csv
    run_ids = evaluate_round(
        load_request_logs(args.log_dir),
        read(args.labels),
        args.round_id,
        args.label_column,
        metrics_path=args.output_metrics,
        joined_path=args.output_joined,  # paths to write the metrics and joined predictions to, if provided
    )

    for version, run_id in run_ids.items():
        print(f"Round {args.round_id}, model version {version}: logged run {run_id}")


if __name__ == "__main__":
    main()
