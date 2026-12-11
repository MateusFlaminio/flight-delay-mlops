"""Train the baseline flight delay classifier and log everything to MLflow.

How to run it:
    uv run python -m src.models.train                      # train, log and register
    uv run python -m src.models.train --stage              # same, then mark it @staging (CI/CD)
    uv run python -m src.models.train --promote            # same, then make it the production model
    uv run python -m src.models.train --sample-frac 0.05   # quick try on 5% of the flights

Where the results go: MLflow reads MLFLOW_TRACKING_URI from the environment or
from .env (for example http://localhost:5001 locally, or http://<VM1_IP>:5000).
If it isn't set, MLflow just writes to a local ./mlflow.db file.

Which rows are used (params.yaml -> training), so training fits in the 4 GB of
VM1 and follows drift:
- the classifier learns from the newest `max_train_rows` flights: released live
  flights first (newest first), then the newest 2022-23 flights;
- the feature steps (delay history, airport traffic, codes) also see a uniform
  sample of `history_rows` older flights, so the history covers past months and
  last year's same month;
- the quality gate tests the newest `test_months` months, grown back until they
  hold `min_test_rows` flights.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from dotenv import load_dotenv
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.live_data import (
    LIVE_DIR,
    SOURCE_COLUMN,
    combine_flights,
    live_data_version,
    live_files,
    load_live_flights,
)
from src.data.preprocess import (
    MODERATE,
    ON_TIME,
    SEVERE,
    TARGET_COLUMN,
    parse_flight_dates,
)
from src.data.split import month_index, month_label, recent_holdout_split
from src.features.build_features import FlightFeatures
from src.features.delay_history import DelayHistoryFeatures, load_history_params
from src.models.decision import ClassWeightedClassifier, tune_weights
from src.models.registry import model_env_name, promote_to_production, set_staging

DATA_PATH = ROOT / "data/processed/flights_clean.parquet"
PARAMS_PATH = ROOT / "params.yaml"

# Default values of params.yaml -> training
TRAINING_DEFAULTS = {
    # Newest months held out for the test metrics and the quality gate. Several
    # months: a steadier score than one month (December alone is the hardest
    # month of the year and swings with the weather).
    "test_months": 3,
    # The test window grows back month by month until it has this many flights
    # (the newest months may be live months with only a few labels)
    "min_test_rows": 100_000,
    # Newest flights the classifier trains on (live first). Bounded by VM1's 3 GB
    # training container. Newest rows beat a sample spread over the year, and 2M
    # rows didn't beat 1M once the decision weights are tuned (2023-10..12 macro-F1:
    # 1M 0.384, 2M 0.379, at +0.8 GB peak memory).
    "max_train_rows": 1_000_000,
    # Extra uniform sample of OLDER flights, only for the feature steps (delay
    # history, traffic, codes), so the history reaches past months and last year
    "history_rows": 1_000_000,
}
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
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

# Memory-lean loading: text as categories, small number types (13M rows: about
# 0.35 GB instead of 1.8 GB). Only cast when the column has no missing values.
TEXT_COLUMNS = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "ORIGIN_CITY_NAME",
    "DEST",
    "DEST_CITY_NAME",
]
SMALL_TYPES = {
    "DAY_OF_WEEK": "int8",
    "CRS_DEP_TIME": "int16",
    "CRS_ARR_TIME": "int16",
    "DISTANCE": "float32",
}
SEED = 42
PREDICT_CHUNK_ROWS = 500_000
# The decision weights (src/models/decision.py) are tuned on the newest month of the
# classifier's rows; with fewer rows there, or before it, they stay 1.0 (plain argmax)
MIN_TUNE_ROWS = 5_000

# The test window with the pre-refit model's predictions, saved in every run:
# the registered model is refit on these months, so src/models/compare.py
# judges it by these predictions instead of scoring the refit model itself.
TEST_WINDOW_ARTIFACT = "comparison/test_window.parquet"


def load_training_params(path=PARAMS_PATH):
    """params.yaml -> the `training` section, with the defaults as a fallback."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    section = (data or {}).get("training") or {}
    unknown = sorted(set(section) - set(TRAINING_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown key(s) in {path.name} -> training: {unknown}. "
            f"Valid keys: {sorted(TRAINING_DEFAULTS)}"
        )
    return {**TRAINING_DEFAULTS, **section}


def build_pipeline(params=PARAMS, history_params=None, weights=None):
    """
    Raw flights -> numbers -> gradient boosting.
    FlightFeatures: time, calendar, distance, airport traffic, category codes.
    DelayHistoryFeatures: how often this airline / airport / route / flight was
    late in past months, weighted by recency (needs the labels, so the Pipeline
    passes y to it in fit).
    The classifier's probabilities are weighted per class before the most likely
    one is picked (`weights`, see src/models/decision.py; None = plain argmax).
    """
    history_params = history_params or load_history_params(PARAMS_PATH)
    features = FeatureUnion(
        [
            ("flight", FlightFeatures()),
            ("history", DelayHistoryFeatures(**history_params)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline(
        [
            ("features", features),
            ("model", ClassWeightedClassifier(LGBMClassifier(**params), weights)),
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


def read_flights(path, columns):
    """
    Parquet -> DataFrame, one column at a time, with TEXT_COLUMNS as categories
    and SMALL_TYPES. Peak memory is the final frame plus one column, instead of
    a whole Arrow table plus its pandas copy.
    """
    frame = {}
    for name in columns:
        table = pq.read_table(
            path,
            columns=[name],
            read_dictionary=[name] if name in TEXT_COLUMNS else None,
        )
        values = table.column(0).to_pandas()
        del table
        if name in SMALL_TYPES and not values.isna().any():
            values = values.astype(SMALL_TYPES[name])
        frame[name] = values
    return pd.DataFrame(frame)


def label_names(labels):
    """Class numbers 1/2/3 -> a category of the class names the API answers with."""
    labels = pd.Series(labels)
    codes = labels.map({number: i for i, number in enumerate(CLASS_NAMES)})
    if codes.isna().any():
        raise ValueError(f"unknown label value(s): {sorted(set(labels[codes.isna()]))}")
    return pd.Categorical.from_codes(codes.to_numpy("int8"), categories=LABELS)


def load_data(path=DATA_PATH, sample_frac=None, live_dir=LIVE_DIR):
    """
    The clean 2022-23 flights + live flights whose labels were released
    (data/joined, never sandbox), keeping only the API columns, the label (as a
    name) and SOURCE ("bts" / "live"). Text columns are categories.
    """
    flights = read_flights(path, [*INPUT_COLUMNS, TARGET_COLUMN])
    if live_dir is not None:
        live = load_live_flights(INPUT_COLUMNS, files=live_files(live_dir))
        flights = combine_flights(flights, live)
    else:
        flights = combine_flights(flights, None)
    if sample_frac:
        flights = flights.sample(frac=sample_frac, random_state=SEED)
    flights[TARGET_COLUMN] = label_names(flights[TARGET_COLUMN].to_numpy())
    return flights


def select_training_rows(flights, max_rows, history_rows, seed=SEED):
    """
    Which rows to learn from, as positions in `flights`:
    - recent: the newest `max_rows` flights for the classifier. Live flights
      come first (newest first), then 2022-23 flights, newest first. After a
      drift, the model is trained on what the API sees now.
    - history_extra: a uniform sample of `history_rows` of the remaining (older)
      flights, used only to fit the feature steps, so the delay history still
      covers earlier months and the same month of last year.
    """
    dates = parse_flight_dates(flights["FL_DATE"]).to_numpy()
    is_live = (flights[SOURCE_COLUMN] == "live").to_numpy()
    # lexsort: the last key sorts first -> live first, then newest date first
    order = np.lexsort((-dates.astype("int64"), ~is_live))
    recent = np.sort(order[:max_rows])
    older = order[max_rows:]
    if len(older) > history_rows:
        older = np.random.default_rng(seed).choice(older, history_rows, replace=False)
    return recent, np.sort(older)


def fit_recent(flights, recent, history_extra, params, history_params, weights=None):
    """
    Fit the feature steps on recent + older rows, the classifier on the recent
    rows only. Returns an ordinary fitted Pipeline (what the API loads).
    """
    if history_params["train_gap_max_months"] > history_params["lag_months"]:
        # fit() + transform() below never draws the random training gaps that
        # DelayHistoryFeatures.fit_transform would; fail instead of ignoring it
        raise ValueError(
            "history train_gap_max_months > lag_months is not supported with the "
            "row budgets (the classifier rows are transformed, not fit_transformed)"
        )
    pipeline = build_pipeline(params, history_params, weights)
    features, model = pipeline.named_steps["features"], pipeline.named_steps["model"]
    feature_rows = flights.iloc[np.sort(np.concatenate([recent, history_extra]))]
    features.fit(feature_rows[INPUT_COLUMNS], feature_rows[TARGET_COLUMN])
    del feature_rows
    rows = flights.iloc[recent]
    model.fit(features.transform(rows[INPUT_COLUMNS]), np.asarray(rows[TARGET_COLUMN]))
    return pipeline


def tune_decision_weights(flights, recent, history_extra, params, history_params):
    """
    Decision weights for the classifier, tuned for macro-F1 on the newest month
    of `recent` by a model fit (features and classifier) without that month, so
    no test month decides them. Returns (weights, macro_f1, month), or
    (None, None, None) when either side has fewer than MIN_TUNE_ROWS flights.
    """
    months = month_index(flights.iloc[recent])
    newest = months.max()
    tune_rows = months == newest
    if min(tune_rows.sum(), (~tune_rows).sum()) < MIN_TUNE_ROWS:
        return None, None, None
    pipeline = fit_recent(
        flights, recent[~tune_rows], history_extra, params, history_params
    )
    tune_set = flights.iloc[recent[tune_rows]]
    X = tune_set[INPUT_COLUMNS]
    proba = np.concatenate(
        [
            pipeline.predict_proba(X.iloc[start : start + PREDICT_CHUNK_ROWS])
            for start in range(0, len(X), PREDICT_CHUNK_ROWS)
        ]
    )
    weights, f1 = tune_weights(
        proba,
        np.asarray(tune_set[TARGET_COLUMN]),
        pipeline.classes_,
        fixed_class=CLASS_NAMES[ON_TIME],
    )
    return weights, f1, month_label(newest)


def predict_in_chunks(pipeline, X, chunk_rows=PREDICT_CHUNK_ROWS):
    """predict() in slices, so the feature matrix of a large test set never exists at once."""
    parts = [
        pipeline.predict(X.iloc[start : start + chunk_rows])
        for start in range(0, len(X), chunk_rows)
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=object)


def api_frame(X):
    """
    The column types the API sends (strings, int64, float64), for the logged
    signature and input example: categories and small types are a training-time
    memory detail, and the served model's signature must accept API requests.
    Dates become "YYYY-MM-DD" strings: preprocess.py stores FL_DATE as a
    datetime, but the API sends a string, and a datetime signature makes
    MLflow reject every request.
    """
    X = X.copy()
    for column in X.columns:
        dtype = X[column].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            X[column] = X[column].dt.strftime("%Y-%m-%d")
        elif isinstance(dtype, pd.CategoricalDtype):
            X[column] = X[column].astype(str)
        elif pd.api.types.is_integer_dtype(dtype):
            X[column] = X[column].astype("int64")
        elif pd.api.types.is_float_dtype(dtype):
            X[column] = X[column].astype("float64")
    return X


def log_test_window(test_set, y_pred):
    """
    Log TEST_WINDOW_ARTIFACT: the API fields of the test flights, the true label
    (y_true) and the prediction of the model that never saw them (y_pred).
    """
    window = test_set[INPUT_COLUMNS].reset_index(drop=True)
    window["y_true"] = pd.Categorical(np.asarray(test_set[TARGET_COLUMN]), LABELS)
    window["y_pred"] = pd.Categorical(np.asarray(y_pred), LABELS)
    folder, name = TEST_WINDOW_ARTIFACT.rsplit("/", 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        window.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=folder)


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
    live_dir=LIVE_DIR,
    refit_all=True,
    test_months=None,
    min_test_rows=None,
    max_train_rows=None,
    history_rows=None,
):
    """
    Train, test on the newest months, log it all, and return the new model version.
    live_dir: released live labels (data/joined) added to the training data;
    None = 2022-23 data only. Sandbox data is never used.
    refit_all: after the test months pass the quality gate, select and train
    again with the test months included and register that model. The logged
    test metrics stay those of the model that never saw the test months; the
    deployed model gets the newest months as data and as delay history.
    test_months, min_test_rows, max_train_rows, history_rows: see
    TRAINING_DEFAULTS (None = params.yaml -> training).
    """
    model_name = model_name or model_env_name()
    mlflow.set_experiment(experiment_name)
    settings = load_training_params()
    test_months = int(test_months or settings["test_months"])
    min_test_rows = int(
        settings["min_test_rows"] if min_test_rows is None else min_test_rows
    )
    max_train_rows = int(max_train_rows or settings["max_train_rows"])
    history_rows = int(
        settings["history_rows"] if history_rows is None else history_rows
    )

    # The newest months are kept aside for testing and everything before them is
    # used for training. Never shuffled: the API will always predict future flights.
    flights = load_data(data_path, sample_frac, live_dir)
    used_live_files = live_files(live_dir) if live_dir is not None else []
    train_set, test_set, n_test_months = recent_holdout_split(
        flights, test_months=test_months, min_test_rows=min_test_rows
    )
    X_test, y_test = test_set[INPUT_COLUMNS], np.asarray(test_set[TARGET_COLUMN])
    # Keep positions into `flights`, not a second copy of the training months
    train_positions = flights.index.get_indexer(train_set.index)
    history_months = month_range(train_set)
    candidates = train_set[["FL_DATE", SOURCE_COLUMN]]
    del train_set
    recent, history_extra = select_training_rows(
        candidates, max_train_rows, history_rows
    )
    del candidates
    recent, history_extra = train_positions[recent], train_positions[history_extra]
    recent_set = flights.iloc[recent]
    print(
        f"train: {len(recent):,} newest rows ({month_range(recent_set)}) "
        f"+ {len(history_extra):,} older rows for the history | "
        f"test: {len(X_test):,} rows ({month_range(test_set)})"
    )

    history_params = load_history_params(PARAMS_PATH)
    with mlflow.start_run(run_name="baseline"):
        # Decision weights first (one extra fit, without the newest training month),
        # then the gate model with them; the refit below reuses the same weights
        weights, tune_f1, tune_month = tune_decision_weights(
            flights, recent, history_extra, params, history_params
        )
        if weights:
            print(
                f"decision weights {weights} (macro-F1 {tune_f1:.4f} on {tune_month})"
            )
            mlflow.log_params({f"decision_weight_{c}": w for c, w in weights.items()})
            mlflow.log_params({"decision_tune_month": tune_month})
            mlflow.log_metric("decision_tune_f1_macro", tune_f1)
        else:
            print("decision weights: not tuned (too few rows), plain argmax")

        # Train
        pipeline = fit_recent(
            flights, recent, history_extra, params, history_params, weights
        )

        # See how it does on the months it has never seen.
        # Macro-F1 is the main score: every class counts the same, not just on_time.
        y_pred = predict_in_chunks(pipeline, X_test)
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
        mlflow.log_params({f"history_{k}": v for k, v in history_params.items()})
        mlflow.log_params(
            {
                # Row budgets (params.yaml -> training)
                "max_train_rows": max_train_rows,
                "history_rows": history_rows,
                "min_test_rows": min_test_rows,
                # The classifier's rows: the newest training flights
                "n_train": len(recent),
                "n_history_extra": len(history_extra),
                "n_test": len(X_test),
                "n_test_months": n_test_months,
                "sample_frac": sample_frac or 1.0,
                "train_months": month_range(recent_set),
                "history_months": history_months,
                "test_months": month_range(test_set),
                # Which data the model learned from
                "n_train_bts": int((recent_set[SOURCE_COLUMN] == "bts").sum()),
                "n_train_live": int((recent_set[SOURCE_COLUMN] == "live").sum()),
                "n_live_files": len(used_live_files),
            }
        )
        mlflow.set_tag("live_data_md5", live_data_version(used_live_files))
        # mlflow already logs git commit and mlflow.source.git.commit
        mlflow.set_tag("data_md5", data_version(data_path=data_path))
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

        mlflow.log_text(matrix.to_csv(), "confusion_matrix.csv")
        # For the champion comparison (compare.py): what the pre-refit model predicted
        log_test_window(test_set, y_pred)

        # if the model is weak -> stop here and don't register it, so the API doesn't use it
        probs = check_quality_gate(metrics, gate) if gate else []
        mlflow.set_tag("quality_gate", "passed" if not probs else "failed")
        if probs:
            raise QualityGateError(f"Model didn't pass the quality gate: {probs}")

        # Deployed model: same selection rules with the test months included,
        # so the newest months (and live data) become the classifier's rows
        if refit_all:
            recent, history_extra = select_training_rows(
                flights, max_train_rows, history_rows
            )
            final_set = flights.iloc[recent]
            print(
                f"refit on the {len(recent):,} newest rows "
                f"({month_range(final_set)}) + {len(history_extra):,} older rows"
            )
            pipeline = fit_recent(
                flights, recent, history_extra, params, history_params, weights
            )
        else:
            final_set = recent_set
        n_final_live = int((final_set[SOURCE_COLUMN] == "live").sum())
        mlflow.log_params(
            {
                "refit_all_data": refit_all,
                "final_train_months": month_range(final_set),
                "n_final_train": len(final_set),
                "n_final_history_extra": len(history_extra),
                "n_final_train_live": n_final_live,
            }
        )
        # Workflow 5 reads this line for its job summary (0 = no live data reached CI)
        print(f"live rows in the registered model: {n_final_live:,}")

        # Save the model in MLflow and register it as a new version
        example = api_frame(X_test.head())
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            # Remembers which columns and types the model expects (API types)
            signature=infer_signature(example, y_pred[:5]),
            input_example=example,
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
    parser.add_argument(
        "--live-data",
        default=str(LIVE_DIR),
        help="folder of released live labels to train on (default data/joined)",
    )
    parser.add_argument(
        "--no-live-data", action="store_true", help="train on the 2022-23 data only"
    )
    parser.add_argument(
        "--no-refit",
        action="store_true",
        # model can have better performance if it sees the gate's test month,
        # but takes longer to train (trains twice)
        help="register the model trained without the test month (faster)",
    )
    args = parser.parse_args()
    train(
        experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME,
        sample_frac=args.sample_frac,
        promote=args.promote,
        stage=args.stage,
        live_dir=None if args.no_live_data else Path(args.live_data),
        refit_all=not args.no_refit,
    )
