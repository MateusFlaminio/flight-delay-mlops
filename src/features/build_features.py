"""Flights -> numeric features for the delay classifier.

FlightFeatures: fit learns airport/carrier codes + traffic shares, transform builds the features.
Works on the full dataset or a single API request.

run: uv run python src/features/build_features.py
    -> data/processed/features.parquet (features + FL_DATE + label)
    -> data/processed/feature_builder.joblib (fitted FlightFeatures, reuse for new flights)

IDEA1:
- maybe days to the nearest holiday could be a nice feature... check with the :,)

IDEA2:
- potential improvement on time representation:
    * Kazemi et al., 2019, "Time2Vec: Learning a Vector Representation of Time."
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Repo root, so the script runs from any folder (python features/build_features.py, python -m ...)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import TARGET_COLUMN

MINUTES_PER_DAY = 24 * 60
UNKNOWN_CODE = -1

DEFAULT_INPUT_PATH = ROOT / "data/processed/flights_clean.parquet"
DEFAULT_OUTPUT_PATH = ROOT / "data/processed/features.parquet"
BUILDER_FILENAME = "feature_builder.joblib"

# Computed row by row, nothing learned
ROW_FEATURES = [
    "DEP_MINUTE",
    "DEP_HOUR",
    "DEP_SIN",
    "DEP_COS",
    "DISTANCE",
    "DAY",
    "DAY_SIN",
    "DAY_COS",
    "MONTH",
    "MONTH_SIN",
    "MONTH_COS",
]

# Learned in fit: share of training flights per airport (busy hubs vs small airports)
TRAFFIC_FEATURES = ["ORIGIN_TRAFFIC", "DEST_TRAFFIC"]

# Text columns, replaced by the integer code learned in fit
CATEGORICAL_FEATURES = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "ORIGIN_STATE",
    "DEST_STATE",
]

FEATURE_NAMES = ROW_FEATURES + TRAFFIC_FEATURES + CATEGORICAL_FEATURES

# Not a feature: kept in the dataset only so training can split chronologically
DATE_COLUMN = "FL_DATE"


def hhmm_to_minutes(values):
    """
    input: 0-2359 integer or string, e.g. 0, 5, 30, 1234, 2359
    output: time in minutes
    """
    hhmm = pd.to_numeric(values, errors="coerce")
    return (hhmm // 100 % 24) * 60 + hhmm % 100


def state_code(city_names):
    """
    example: "Allentown/Bethlehem/Easton, PA" -> "PA"
    """
    return city_names.astype(str).str.rsplit(", ", n=1).str[-1].str.strip()


def clean_code(values):
    return values.astype(str).str.strip().str.upper()


def row_features(flights):
    """
    Row-by-row features + the cleaned text keys. No label needed, nothing learned.
    Leak columns (DEP_DELAY_GROUP, ARR_DELAY_GROUP) are not used.
    """
    if isinstance(flights, dict):
        flights = [flights]
    flights = pd.DataFrame(flights).reset_index(drop=True)
    dates = pd.to_datetime(flights["FL_DATE"], format="%Y-%m-%d", errors="coerce")
    dep = hhmm_to_minutes(flights["CRS_DEP_TIME"])

    features = pd.DataFrame(index=flights.index)

    # Time of day: delays build up through the day
    features["DEP_MINUTE"] = dep
    features["DEP_HOUR"] = dep // 60
    features["DEP_SIN"] = np.sin(2 * np.pi * dep / MINUTES_PER_DAY)
    features["DEP_COS"] = np.cos(2 * np.pi * dep / MINUTES_PER_DAY)

    # Careful with timezones!!!!
    features["DISTANCE"] = pd.to_numeric(flights["DISTANCE"], errors="coerce")

    # Calendar: circular representation of month and day-of-month
    month = dates.dt.month
    day = dates.dt.day
    features["DAY"] = day
    features["DAY_SIN"] = np.sin(2 * np.pi * (day - 1) / 31)
    features["DAY_COS"] = np.cos(2 * np.pi * (day - 1) / 31)
    features["MONTH"] = month
    features["MONTH_SIN"] = np.sin(2 * np.pi * (month - 1) / 12)
    features["MONTH_COS"] = np.cos(2 * np.pi * (month - 1) / 12)

    # Categorical keys (still text here)
    features["OP_UNIQUE_CARRIER"] = clean_code(flights["OP_UNIQUE_CARRIER"])
    features["ORIGIN"] = clean_code(flights["ORIGIN"])
    features["DEST"] = clean_code(flights["DEST"])

    # probably we don't need to learn the state codes, but let's keep them for now
    features["ORIGIN_STATE"] = state_code(flights["ORIGIN_CITY_NAME"])
    features["DEST_STATE"] = state_code(flights["DEST_CITY_NAME"])
    return features


class FlightFeatures(BaseEstimator, TransformerMixin):
    """
    fit:      codes_ (text to integer sorted alphabetically, e.g. "ABE": 0, ... for the ORIGIN column})
               and traffic_ (share of training flights per airport)
    transform: all-numeric features. Unseen text -> -1, unseen airport -> traffic 0.
    IDEA: maybe we could train with -1 in the training samples, just to make the model robust to unseen airports.
    """

    def fit(self, X, y=None):
        rows = row_features(X)
        self.codes_ = {
            column: {
                value: code for code, value in enumerate(sorted(rows[column].unique()))
            }
            for column in CATEGORICAL_FEATURES
        }
        self.traffic_ = {
            side: rows[side].value_counts(normalize=True).to_dict()
            for side in ("ORIGIN", "DEST")
        }
        return self

    def transform(self, X):
        rows = row_features(X)
        table = rows[ROW_FEATURES].astype("float32")
        for side in ("ORIGIN", "DEST"):
            table[f"{side}_TRAFFIC"] = (
                rows[side].map(self.traffic_[side]).fillna(0.0).astype("float32")
            )
        for column in CATEGORICAL_FEATURES:
            table[column] = (
                rows[column]
                .map(self.codes_[column])
                .fillna(UNKNOWN_CODE)
                .astype("int16")
            )
        return table

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


def main():
    # Import through the package -> the saved builder is able to load anywhere
    from src.features.build_features import FlightFeatures

    parser = argparse.ArgumentParser(description="Build the model-ready feature table.")
    parser.add_argument("input_path", nargs="?", default=DEFAULT_INPUT_PATH)
    parser.add_argument("output_path", nargs="?", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    flights = pd.read_parquet(args.input_path)

    builder = FlightFeatures().fit(flights)
    table = builder.transform(flights)
    table[DATE_COLUMN] = pd.to_datetime(
        flights[DATE_COLUMN], format="%Y-%m-%d"
    ).to_numpy()
    table[TARGET_COLUMN] = flights[TARGET_COLUMN].to_numpy(dtype="int8")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_path, index=False)
    print(f"Saved {output_path}: {len(table):,} rows x {len(FEATURE_NAMES)} features")

    builder_path = output_path.parent / BUILDER_FILENAME
    joblib.dump(builder, builder_path)
    print(f"Saved {builder_path}")


if __name__ == "__main__":
    main()
