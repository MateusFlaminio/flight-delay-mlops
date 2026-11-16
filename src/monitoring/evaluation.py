"""Historical performance of the deployed model, per round, once delayed labels arrive.

The API's predictions for a round are logged when it serves them;
the ground-truth labels for that round are released later
This module scores those predictions
against the labels

Flow FOR ONE ROUND:
    join_predictions_with_ground_truth(predictions, ground_truth)
        -> one row per flight with y_true and y_pred
        (not implemented yet: waiting on the request-log and label formats)
    compute_round_metrics(y_true, y_pred)
        -> Macro-F1 (main score), accuracy, per-class F1, class counts and the
           confusion matrix over on_time / moderate_delay / severe_delay
    log_round_metrics(metrics, round_id, model_version)
        -> one MLflow run in the "production_monitoring" experiment, tagged with
           round_id and model_version; the confusion matrix is saved as a JSON artifact
"""

import math

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.models.train import CLASS_NAMES

LABELS = list(CLASS_NAMES.values())  # ["on_time", "moderate_delay", "severe_delay"]
MONITORING_EXPERIMENT_NAME = "production_monitoring"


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


def join_predictions_with_ground_truth(
    predictions: pd.DataFrame, ground_truth: pd.DataFrame
) -> pd.DataFrame:
    """
    match each logged prediction with its ground truth label, based on the unique identifier of the sample

    TODO: depends on request-log format (MATEUS), and label format (ULISSES).
    Agree on a join key (e.g. request_id + row index), round_id and model_version, then implement.
    Expected output columns:
    round_id, model_version, y_true, y_pred
    """
    raise NotImplementedError("Waiting on request-log and label formats")
