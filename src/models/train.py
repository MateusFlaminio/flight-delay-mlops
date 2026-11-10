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
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.data.preprocess import MODERATE, ON_TIME, SEVERE, TARGET_COLUMN
from src.data.split import holdout_split
from src.features.build_features import FlightFeatures
from src.models.registry import model_env_name, promote_to_production, set_staging

DATA_PATH = ROOT / "data/processed/flights_clean.parquet"
DEFAULT_EXPERIMENT_NAME = "flight-delay-baseline"

# preprocess.py stores the label as a number; the API has to answer with these
# names, so we train on the names directly and the model predicts them as-is.
CLASS_NAMES = {ON_TIME: "on_time", MODERATE: "moderate_delay", SEVERE: "severe_delay"}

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


def load_data(path=DATA_PATH, sample_frac=None):
    """Load the clean flights, keeping only the API columns and the label (as a name)."""
    flights = pd.read_parquet(path, columns=[*INPUT_COLUMNS, TARGET_COLUMN])
    if sample_frac:
        flights = flights.sample(frac=sample_frac, random_state=42)
    flights[TARGET_COLUMN] = flights[TARGET_COLUMN].map(CLASS_NAMES)
    return flights


def train(
    data_path=DATA_PATH,
    experiment_name=DEFAULT_EXPERIMENT_NAME,
    model_name=None,
    sample_frac=None,
    promote=False,
    stage=False,
    params=PARAMS,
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
        metrics = {
            "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
            "test_accuracy": accuracy_score(y_test, y_pred),
        }
        report = classification_report(y_test, y_pred, digits=4)
        print(report)

        # Keep a record of what we trained and how well it did
        mlflow.log_params(params)
        mlflow.log_params({"n_train": len(X_train), "n_test": len(X_test)})
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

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
