"""Delay history: how often this airline, airport, route or flight was late before.

For every flight and every key (airline, origin, destination, route, the same
scheduled flight, airport x hour, airport x calendar month, ...) this computes two
smoothed rates from past flights of that key:

    HIST_DELAYED_<KEY>  share that arrived 15+ min late (moderate or severe)
    HIST_SEVERE_<KEY>   share that arrived 60+ min late (severe)

Time handling, the part that matters:

- Causal by month. A flight in month m only sees flights from months <= m - lag
  (lag = 1: the month before and older). Its own month is never used, so it
  never sees its own label nor the weather of its own day.
- Recency weighted. A past month k counts with weight 0.5 ** ((m - k) / half_life):
  last month counts the most, a year ago much less.
- Seasonal keys (airport x calendar month, airline x calendar month) only hold the
  same calendar month of past years ("JFK in July"), with their own, longer
  half-life.
- Smoothing: rate = (delayed + A * prior) / (flights + A), with prior = the same
  weighted rate over all flights. Rare keys stay near the overall rate instead
  of 0 or 1.

Stale history (the 2024 problem):
- At inference a flight sees every fitted month before its own. A request in
  2024 from a model fitted on 2022-23 therefore sees history that ends 1-12+
  months earlier, weighted by age: the staler, the more it leans on the prior.
- Optionally, training rows get the same situation: with train_gap_max_months
  > lag_months, fit_transform gives every training flight a random gap of
  lag_months..train_gap_max_months (fixed seed), so a flight in month m sees
  months <= m - gap only. Tested with 12 on 2022 -> 2023 and 2023H1 -> 2023H2:
  it scored lower than the plain 1-month gap (the noisier training features
  cost more than the robustness gained), so it is off by default.
- HIST_GAP_MONTHS tells the model how old the newest visible history is
  (training: the random gap; inference: months since the newest fitted month).
- Refitting on newly released LIVE months (continuous training) refreshes it.
  Sandbox data is a test set and is never fitted (see src/data/live_data.py).

Nothing but the 10 API fields and the label is used: no DEP_DELAY, no outcomes of
other flights on the same day (those are not available when serving).

How it is stored: per key, the (key, month) totals sorted by key and month, as
cumulative sums of month-weighted counts. Any (key, month) lookup is then one
binary search, for 13M training rows or for a single request.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.preprocess import MODERATE, SEVERE, parse_flight_dates
from src.features.build_features import as_frame, clean_code, hhmm_to_minutes

MINUTES_PER_DAY = 24 * 60

# Default values of params.yaml -> history
HISTORY_DEFAULTS = {
    "half_life_months": 6.0,  # recent keys: a month 6 months older counts half
    "seasonal_half_life_months": 12.0,  # calendar-month keys: last year counts half
    "smoothing": 20.0,  # pseudo-flights pulling a key's rate towards the prior
    "lag_months": 1,  # a flight in month m sees months <= m - lag
    "train_gap_max_months": 1,  # training rows: random gap lag..max (= lag: off)
    "random_state": 42,  # seed of the random training gaps
}

# Label names the training code uses (src/models/train.py CLASS_NAMES)
DELAYED_LABELS = {"moderate_delay", "severe_delay"}
SEVERE_LABEL = "severe_delay"

# Text columns -> integer codes learned in fit (unseen / missing -> -1)
CODE_COLUMNS = {"CARRIER": "OP_UNIQUE_CARRIER", "ORIGIN": "ORIGIN", "DEST": "DEST"}

# Number parts and how many values each can take
FIXED_SIZES = {"DEP_HOUR": 24, "ARR_HOUR": 24, "DEP_MIN": MINUTES_PER_DAY, "MONTH": 12}

# Recent keys: weighted by age with half_life_months
RECENT_KEYS = {
    "CARRIER": ("CARRIER",),
    "ORIGIN": ("ORIGIN",),
    "DEST": ("DEST",),
    "ROUTE": ("ORIGIN", "DEST"),
    "CARRIER_ORIGIN": ("CARRIER", "ORIGIN"),
    "CARRIER_DEST": ("CARRIER", "DEST"),
    "CARRIER_ROUTE": ("CARRIER", "ORIGIN", "DEST"),
    "FLIGHT": ("CARRIER", "ORIGIN", "DEST", "DEP_MIN"),  # same scheduled flight
    "ORIGIN_HOUR": ("ORIGIN", "DEP_HOUR"),
    "DEST_HOUR": ("DEST", "ARR_HOUR"),
    "CARRIER_HOUR": ("CARRIER", "DEP_HOUR"),
}
# Seasonal keys: the same calendar month of past years, seasonal_half_life_months
SEASONAL_KEYS = {
    "CARRIER_MONTH": ("CARRIER", "MONTH"),
    "ORIGIN_MONTH": ("ORIGIN", "MONTH"),
    "DEST_MONTH": ("DEST", "MONTH"),
}
KEYS = {**RECENT_KEYS, **SEASONAL_KEYS}
GLOBAL_KEY = "ALL"  # every flight: the prior

TARGETS = ("DELAYED", "SEVERE")
GAP_FEATURE = "HIST_GAP_MONTHS"  # months between the flight and its newest history
HISTORY_FEATURES = [GAP_FEATURE] + [
    f"HIST_{target}_{key}" for key in KEYS for target in TARGETS
]

# Months a key's history may span in the composite (key, month) number
MONTH_SPAN = 100_000


def load_history_params(path):
    """params.yaml -> the `history` section, with the defaults as a fallback."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    section = (data or {}).get("history") or {}
    unknown = sorted(set(section) - set(HISTORY_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown key(s) in {path.name} -> history: {unknown}. "
            f"Valid keys: {sorted(HISTORY_DEFAULTS)}"
        )
    return {**HISTORY_DEFAULTS, **section}


def delay_flags(y):
    """Labels (1/2/3 or on_time/moderate_delay/severe_delay) -> (delayed, severe) 0/1."""
    y = pd.Series(np.asarray(y))
    if pd.api.types.is_numeric_dtype(y):
        return (y >= MODERATE).to_numpy("float64"), (y == SEVERE).to_numpy("float64")
    y = y.astype(str)
    return (
        y.isin(DELAYED_LABELS).to_numpy("float64"),
        (y == SEVERE_LABEL).to_numpy("float64"),
    )


def month_index(flights):
    """FL_DATE -> year * 12 + month - 1, so months compare across years."""
    dates = parse_flight_dates(flights["FL_DATE"])
    return (dates.dt.year * 12 + dates.dt.month - 1).to_numpy("int64")


class DelayHistoryFeatures(BaseEstimator, TransformerMixin):
    """
    fit(X, y):      learns the codes and the month-by-month delay history of
                    every key (X = raw API fields with FL_DATE, y = delay class).
    fit_transform:  fit, then features for the training rows with a random gap
                    per row (lag_months..train_gap_max_months), so the model
                    learns how far to trust history of different ages.
    transform:      HIST_* features for any flights, including a single request.
                    A flight only sees months <= its month - lag_months, so a
                    row never sees its own label.
    """

    def __init__(
        self,
        half_life_months=HISTORY_DEFAULTS["half_life_months"],
        seasonal_half_life_months=HISTORY_DEFAULTS["seasonal_half_life_months"],
        smoothing=HISTORY_DEFAULTS["smoothing"],
        lag_months=HISTORY_DEFAULTS["lag_months"],
        train_gap_max_months=HISTORY_DEFAULTS["train_gap_max_months"],
        random_state=HISTORY_DEFAULTS["random_state"],
    ):
        self.half_life_months = half_life_months
        self.seasonal_half_life_months = seasonal_half_life_months
        self.smoothing = smoothing
        self.lag_months = lag_months
        self.train_gap_max_months = train_gap_max_months
        self.random_state = random_state

    # --- keys -----------------------------------------------------------

    def _parts(self, flights):
        """Raw flights -> integer parts of the keys (-1 = unknown) + month index."""
        months = month_index(flights)
        dep = hhmm_to_minutes(flights["CRS_DEP_TIME"])
        arr = hhmm_to_minutes(flights["CRS_ARR_TIME"])
        parts = {
            "DEP_MIN": dep,
            "DEP_HOUR": dep // 60,
            "ARR_HOUR": arr // 60,
            "MONTH": pd.Series(months % 12),
        }
        parts = {
            name: values.fillna(-1).to_numpy("int64") for name, values in parts.items()
        }
        for name, column in CODE_COLUMNS.items():
            # Position in the learned categories; unseen or missing -> -1
            parts[name] = (
                pd.Index(self.categories_[name])
                .get_indexer(clean_code(flights[column]))
                .astype("int64")
            )
        return parts, months

    def _key(self, parts, name, n):
        """One int64 per flight for key `name`; -1 when any part is unknown."""
        if name == GLOBAL_KEY:
            return np.zeros(n, dtype="int64")
        key = np.zeros(n, dtype="int64")
        unknown = np.zeros(n, dtype=bool)
        for part in KEYS[name]:
            values = parts[part]
            unknown |= values < 0
            key = key * self.sizes_[part] + np.maximum(values, 0)
        return np.where(unknown, -1, key)

    def _rate(self, name):
        """Decay per month (natural log) of a key's history."""
        seasonal = name in SEASONAL_KEYS
        half_life = (
            self.seasonal_half_life_months if seasonal else self.half_life_months
        )
        return math.log(2) / float(half_life)

    # --- fit -------------------------------------------------------------

    def fit(self, X, y):
        if y is None:
            raise ValueError("DelayHistoryFeatures needs the labels (y) to fit")
        if self.lag_months < 1:
            raise ValueError(f"lag_months must be >= 1, got {self.lag_months}")
        for name in ("half_life_months", "seasonal_half_life_months"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")

        flights = as_frame(X)
        self.categories_ = {
            name: sorted(clean_code(flights[column]).dropna().unique())
            for name, column in CODE_COLUMNS.items()
        }
        self.sizes_ = {
            **FIXED_SIZES,
            **{name: max(len(cats), 1) for name, cats in self.categories_.items()},
        }
        parts, months = self._parts(flights)
        delayed, severe = delay_flags(y)
        if len(delayed) != len(flights):
            raise ValueError("X and y have different lengths")

        self.first_month_ = int(months.min())
        self.last_month_ = int(months.max())
        if self.last_month_ - self.first_month_ >= MONTH_SPAN:
            raise ValueError("history spans too many months")

        self.history_ = {}
        for name in [GLOBAL_KEY, *KEYS]:
            key = self._key(parts, name, len(flights))
            known = key >= 0
            frame = pd.DataFrame(
                {
                    "key": key[known],
                    "month": months[known] - self.first_month_,
                    "n": 1.0,
                    "DELAYED": delayed[known],
                    "SEVERE": severe[known],
                }
            )
            per_month = frame.groupby(["key", "month"], sort=True).sum().reset_index()
            # Weight month k by exp(rate * k); a query at month m multiplies by
            # exp(-rate * m), which gives exp(-rate * (m - k)) for every k.
            scale = np.exp(self._rate(name) * per_month["month"].to_numpy("float64"))
            cumulative = (
                per_month[["n", *TARGETS]].mul(scale, axis=0).groupby(per_month["key"])
            ).cumsum()
            self.history_[name] = {
                "index": (
                    per_month["key"].to_numpy("int64") * MONTH_SPAN
                    + per_month["month"].to_numpy("int64")
                ),
                **{
                    column: cumulative[column].to_numpy("float64")
                    for column in ("n", *TARGETS)
                },
            }
        return self

    # --- transform ---------------------------------------------------------

    def _lookup(self, name, key, months, lags):
        """Weighted (flights, delayed, severe) of `key` over months <= month - lag."""
        table = self.history_[name]
        if len(table["index"]) == 0:
            return {column: np.zeros(len(key)) for column in ("n", *TARGETS)}
        visible = months - lags - self.first_month_  # newest usable month
        usable = (key >= 0) & (visible >= 0)
        query = np.where(usable, key, 0) * MONTH_SPAN + np.clip(
            visible, 0, MONTH_SPAN - 1
        )
        at = np.searchsorted(table["index"], query, side="right") - 1
        safe = np.maximum(at, 0)
        found = usable & (at >= 0) & (table["index"][safe] // MONTH_SPAN == key)
        age = np.exp(-self._rate(name) * (months - self.first_month_))
        return {
            column: np.where(found, table[column][safe] * age, 0.0)
            for column in ("n", *TARGETS)
        }

    def transform(self, X):
        flights = as_frame(X)
        parts, months = self._parts(flights)
        lags = np.full(len(flights), int(self.lag_months), dtype="int64")
        return self._features(flights.index, parts, months, lags)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        flights = as_frame(X)
        parts, months = self._parts(flights)
        return self._features(flights.index, parts, months, self._training_lags(months))

    def _training_lags(self, months):
        """
        Random gap per training row, lag_months..train_gap_max_months, never so
        large that the row would see no month at all (only the very first month
        of the data has no history). Fixed seed: same data -> same features.
        """
        low = int(self.lag_months)
        high = max(low, int(self.train_gap_max_months))  # <= lag: no random gap
        rng = np.random.default_rng(self.random_state)
        lags = rng.integers(low, high + 1, size=len(months))
        room = np.maximum(
            months - self.first_month_, low
        )  # gap that still sees month 0
        return np.minimum(lags, room).astype("int64")

    def _features(self, index, parts, months, lags):
        n = len(months)
        # Months between the flight and the newest history it can see
        newest = np.minimum(months - lags, self.last_month_)
        table = {GAP_FEATURE: (months - newest).astype("float32")}

        # Prior: the same weighted rate over all flights (NaN = no history at all)
        overall = self._lookup(
            GLOBAL_KEY, self._key(parts, GLOBAL_KEY, n), months, lags
        )
        has_history = overall["n"] > 0
        prior = {
            target: np.where(
                has_history,
                overall[target] / np.where(has_history, overall["n"], 1),
                np.nan,
            )
            for target in TARGETS
        }

        smoothing = float(self.smoothing)
        for name in KEYS:
            sums = self._lookup(name, self._key(parts, name, n), months, lags)
            for target in TARGETS:
                rate = (sums[target] + smoothing * prior[target]) / (
                    sums["n"] + smoothing
                )
                table[f"HIST_{target}_{name}"] = rate.astype("float32")
        return pd.DataFrame(table, index=index)[HISTORY_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(HISTORY_FEATURES, dtype=object)
