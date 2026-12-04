"""Train the baseline flight delay classifier and log everything to MLflow.

How to run it:
    uv run python -m src.models.train                      # train, log and register
    uv run python -m src.models.train --stage              # same, then mark it @staging (CI/CD)
    uv run python -m src.models.train --promote            # same, then make it the production model
    uv run python -m src.models.train --sample-frac 0.05   # quick try on 5% of the flights

Where the results go: MLflow reads MLFLOW_TRACKING_URI from the environment or
from .env (for example http://localhost:5001 locally, or http://<VM1_IP>:5000).
If it isn't set, MLflow just writes to a local ./mlflow.db file.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from src.data.preprocess import MODERATE, ON_TIME, SEVERE, TARGET_COLUMN
from src.data.split import holdout_split, month_index, month_label
from src.features.build_features import FlightFeatures
from src.models.registry import model_env_name, promote_to_production, set_staging

DATA_PATH = ROOT / "data/processed/flights_clean.parquet"
DEFAULT_EXPERIMENT_NAME = "flight-delay-baseline"

# preprocess.py stores the label as a number; the API has to answer with these
# names, so we train on the names directly and the model predicts them as-is.
CLASS_NAMES = {ON_TIME: "on_time", MODERATE: "moderate_delay", SEVERE: "severe_delay"}

LABELS = list(CLASS_NAMES.values())

# A model is only registered if it passes these checks on the test month.
# Always predicting on_time scores about 0.29 macro-F1, so 0.33 rules that out.
QUALITY_GATE = {
    "min_f1_macro": float(os.getenv("MIN_F1_MACRO", "0.33")),
    # Every class must make up at least 1% of the predictions
    "min_pred_share": 0.01,
}


# Exactly the fields the API receives (FlightRecord in serving/schemas.py).
# The model only ever sees these, so nothing known after departure can sneak in.
INPUT_COLUMNS = [
    "DAY_OF_WEEK",
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "ORIGIN_CITY_NAME",
    "DEST",
    "DEST_CITY_NAME",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "DISTANCE",
]

PARAMS = {
    "max_iter": 200,
    "learning_rate": 0.1,
    # About 79% of flights are on time. Without this the model would mostly
    # predict on_time and almost never catch a delay.
    "class_weight": "balanced",
    "random_state": 42,
}


def build_pipeline(params=PARAMS):
    """FlightFeatures turns raw flights into numbers, then gradient boosting classifies them."""
    return Pipeline(
        [
            ("features", FlightFeatures()),
            ("model", HistGradientBoostingClassifier(**params)),
        ]
    )


# Helpers for quality gate checks
class QualityGateError(RuntimeError):
    """New model didn't pass the quality gate - too weak"""


def evaluate(y_true, y_pred):
    """overall scores plus metrics and pred share per class"""
    metrics = {
        "test_f1_macro": f1_score(y_true, y_pred, average="macro"),
        "test_accuracy": accuracy_score(y_true, y_pred),
    }
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    y_pred = pd.Series(y_pred)

    for i, label in enumerate(LABELS):
        metrics[f"test_precision_{label}"] = precision[i]
        metrics[f"test_recall_{label}"] = recall[i]
        metrics[f"test_f1_{label}"] = f1[i]
        metrics[f"test_pred_share_{label}"] = (y_pred == label).mean()
    return metrics


def check_quality_gate(metrics, gate=QUALITY_GATE):
    """List of reasons for the gate failure, empty if everything alright :)"""
    probs = []
    if metrics["test_f1_macro"] < gate["min_f1_macro"]:
        probs.append(
            f"f1_macro={metrics['test_f1_macro']:.4f} < {gate['min_f1_macro']:.4f}"
        )
    for label in LABELS:
        if metrics[f"test_pred_share_{label}"] < gate["min_pred_share"]:
            probs.append(
                f"pred_share_{label}={metrics[f'test_pred_share_{label}']:.4f} < {gate['min_pred_share']:.4f}"
            )
    return probs


def load_data(path=DATA_PATH, sample_frac=None):
    """Load the clean flights, keeping only the API columns and the label (as a name)."""
    # Sample one parquet row group at a time, so the full ~13M rows are never in
    # memory at once (the CI VM has 4 GB of RAM in total).
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    parquet_file = pq.ParquetFile(path)
    if not sample_frac:
        flights = parquet_file.read(columns=columns).to_pandas()
    else:
        rng = np.random.default_rng(42)
        parts = []
        for i in range(parquet_file.num_row_groups):
            group = parquet_file.read_row_group(i, columns=columns)
            n_keep = round(group.num_rows * sample_frac)
            # sorted -> keeps the chronological order of the file
            keep = np.sort(rng.choice(group.num_rows, size=n_keep, replace=False))
            parts.append(group.take(keep))
            del group
        flights = pa.concat_tables(parts).to_pandas()
        del parts
    flights[TARGET_COLUMN] = flights[TARGET_COLUMN].map(CLASS_NAMES)
    return flights


def data_version(lock_path=ROOT / "dvc.lock", data_path=DATA_PATH):
    'md5 that DVC recorded for then clean dataset, or "unknown" if it is not found'
    try:
        lock = yaml.safe_load(Path(lock_path).read_text())
        outs = lock["stages"]["preprocess"]["outs"]
        wanted = Path(data_path).resolve().relative_to(ROOT).as_posix()
        return next(o["md5"] for o in outs if o["path"] == wanted)
    except OSError, KeyError, StopIteration, ValueError, TypeError:
        return "unknown"


def month_range(flights):
    """'YYYY-MM..YYYY-MM' covered by these flights."""
    months = month_index(flights)
    return f"{month_label(months.min())}..{month_label(months.max())}"


def train(
    data_path=DATA_PATH,
    experiment_name=DEFAULT_EXPERIMENT_NAME,
    model_name=None,
    sample_frac=None,
    promote=False,
    stage=False,
    params=PARAMS,
    gate=QUALITY_GATE,
):
    """Train, test on the most recent month, log it all, and return the new model version."""
    model_name = model_name or model_env_name()
    mlflow.set_experiment(experiment_name)

    # The last month is kept aside for testing and everything before it is used
    # for training. Never shuffled: the API will always predict future flights.
    flights = load_data(data_path, sample_frac)
    train_set, test_set = holdout_split(flights, test_months=1)
    X_train, y_train = train_set[INPUT_COLUMNS], train_set[TARGET_COLUMN]
    X_test, y_test = test_set[INPUT_COLUMNS], test_set[TARGET_COLUMN]
    print(f"train: {len(X_train):,} rows | test: {len(X_test):,} rows")

    with mlflow.start_run(run_name="baseline"):
        # Train
        pipeline = build_pipeline(params)
        pipeline.fit(X_train, y_train)

        # See how it does on the month it has never seen.
        # Macro-F1 is the main score: every class counts the same, not just on_time.
        y_pred = pipeline.predict(X_test)
        metrics = evaluate(y_test, y_pred)
        report = classification_report(y_test, y_pred, digits=4, zero_division=0)
        print(report)
        matrix = pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=LABELS),
            index=[f"true_{label}" for label in LABELS],
            columns=[f"pred_{label}" for label in LABELS],
        )

        # Keep a record of what we trained and how well it did
        mlflow.log_params(params)
        mlflow.log_params(
            {
                "n_train": len(X_train),
                "n_test": len(X_test),
                "sample_frac": sample_frac or 1.0,
                "train_months": month_range(train_set),
                "test_months": month_range(test_set),
            }
        )
        # mlflow already logs git commit and mlflow.source.git.commit
        mlflow.set_tag("data_md5", data_version(data_path=data_path))
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

        mlflow.log_text(matrix.to_csv(), "confusion_matrix.csv")

        # if the model is weak -> stop here and don't register it, so the API doesn't use it
        probs = check_quality_gate(metrics, gate) if gate else []
        mlflow.set_tag("quality_gate", "passed" if not probs else "failed")
        if probs:
            raise QualityGateError(f"Model didn't pass the quality gate: {probs}")

        # Save the model in MLflow and register it as a new version
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            # Remembers which columns and types the model expects
            signature=infer_signature(X_test.head(), y_pred[:5]),
            input_example=X_test.head(),
            # Copies our src/ code into the model, so it also loads on machines
            # that don't have this repo (FlightFeatures lives there)
            code_paths=[str(ROOT / "src")],
            # MLflow's default format (skops) refuses gradient boosting models.
            # cloudpickle is fine because we only load models we trained ourselves.
            serialization_format="cloudpickle",
            registered_model_name=model_name,
        )
        version = str(model_info.registered_model_version)
        print(
            f"test_f1_macro={metrics['test_f1_macro']:.4f} -> {model_name} v{version}"
        )

    # Only with --stage: the CI/CD pipeline tests this version before promoting it
    if stage:
        set_staging(model_name, version)
        print(f"{model_name} v{version} is now @staging")

    # Only with --promote: the API will start using this version
    if promote:
        promote_to_production(model_name, version)
        print(f"{model_name} v{version} is now @production")
    return version


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="Train the baseline model.")
    parser.add_argument(
        "--sample-frac", type=float, default=None, help="train on a fraction of rows"
    )
    parser.add_argument(
        "--promote", action="store_true", help="make the new version the production one"
    )
    parser.add_argument(
        "--stage", action="store_true", help="mark the new version as @staging"
    )
    args = parser.parse_args()
    train(
        experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME,
        sample_frac=args.sample_frac,
        promote=args.promote,
        stage=args.stage,
    )
