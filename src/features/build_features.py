"""Flights -> numeric features for the delay classifier.

The features come from two places:

- FlightFeatures (fit/transform): row-by-row features (time, calendar,
  distance), the airport traffic shares and the integer codes of carriers,
  airports and states. fit should only see the training split; transform then
  works on any flight, including a single request.


- add_window_features(): causal per-origin delay windows. For every flight it
  looks only at the departures that already happened at its cutoff
  (scheduled departure - lead_minutes) and never counts the flight's own
  departure. A window with no departures keeps count = 0 and the rest NaN.
  It needs no fit: it only looks backwards, so it can use the whole dataset.

No leaked post-departure data:
- Window features never use an event at or after the cutoff, and the flight's
  own delay never enters its own features.
- The encoder and traffic shares are fit on the training split only (main()).
- DEP_DELAY (signed minutes, negative = left early) and DEP_DELAY_GROUP are
  read for the window timing and never written out as features. main() fails
  if a DEP_DELAY*/ARR_DELAY* column ends up among the features.

run: uv run python src/features/build_features.py
    -> data/processed/features.parquet (features + FLIGHT_ID + FL_DATE + label)
    -> data/processed/feature_builder.joblib (fitted FlightFeatures)

IDEA1:
- maybe days to the nearest holiday could be a nice feature... check team :,)

IDEA2:
- potential improvement on time representation:
    * Kazemi et al., 2019, "Time2Vec: Learning a Vector Representation of Time."
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import TARGET_COLUMN, parse_flight_dates, DELAY_CLASS_BY_GROUP

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

MINUTES_PER_DAY = 24 * 60
UNKNOWN_CODE = -1

DEFAULT_INPUT_PATH = ROOT / "data/processed/flights_clean.parquet"
DEFAULT_OUTPUT_PATH = ROOT / "data/processed/features.parquet"
PARAMS_PATH = ROOT / "params.yaml"
BUILDER_FILENAME = "feature_builder.joblib"

# Not features: kept in the dataset so training can split chronologically and
# match rows back to flights_clean.parquet.
DATE_COLUMN = "FL_DATE"
FLIGHT_ID_COLUMN = "FLIGHT_ID"
NON_FEATURE_COLUMNS = {FLIGHT_ID_COLUMN, DATE_COLUMN, TARGET_COLUMN}


# Post-departure columns. They time and fill the windows, and are never features.
# DEP_DELAY is signed: negative = left early, so early departures keep their real
# minutes instead of an approximation from the DEP_DELAY_GROUP bucket.
DEP_DELAY_COLUMN = "DEP_DELAY"
DELAY_GROUP_COLUMN = "DEP_DELAY_GROUP"
LEAKY_PREFIXES = ("DEP_DELAY", "ARR_DELAY")

# Columns main() reads from flights_clean.parquet
NEEDED_COLUMNS = [
    DATE_COLUMN,
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "ORIGIN_STATE_ABR",
    "DEST",
    "DEST_STATE_ABR",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "DISTANCE",
    DEP_DELAY_COLUMN,
    DELAY_GROUP_COLUMN,
    "ARR_DELAY",
    "ARR_DELAY_GROUP",
    TARGET_COLUMN,
]

# Each past departure enters a window as signed minutes, clipped to the range of
# the delay groups: -15 is the "more than 15 min early" bucket (group -2) and 180
# the "180+ min late" bucket (group 12). Without the clip, a single 400 min delay
# would dominate an airport average.
CLIP_MIN, CLIP_MAX = -15.0, 180.0
# Same cuts as the target classes: 15+ min late = MODERATE or worse, 60+ = SEVERE
DELAYED_MIN, SEVERE_MIN = 15.0, 60.0

# DEP_DELAY_GROUP is an ordinal bucket of 15 min: -2 = more than 15 min early,
# -1 = 1-15 min early, 0 = 0-14 min late, ..., 12 = 180+ min late.
# The histogram statistics treat the bucket as a number.
DELAY_GROUPS = np.arange(-2.0, 13.0)

# Default values of params.yaml -> features. WindowConfig reads them too, so
# there is one source of truth.
FEATURE_DEFAULTS = {
    "lead_minutes": 0,  # time before the scheduled departure of the prediction
    "windows_minutes": [30, 120, 360],
    "trend_minutes": 60,  # last 60 min vs the 60 min before
    "hist_window_minutes": 120,  # window that also gets median / p90 / max
    "train_end": "2023-07-01",  # first date NOT in the training split
}

# ---------------------------------------------------------------------------
# Feature lists
# ---------------------------------------------------------------------------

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

# What FlightFeatures.transform returns. The window features are added by
# add_window_features(); their names come from the config (window_feature_names).
BUILDER_FEATURES = ROW_FEATURES + TRAFFIC_FEATURES + CATEGORICAL_FEATURES

# Scheduled times (HHMM, local time) checked before building features
TIME_COLUMNS = ["CRS_DEP_TIME", "CRS_ARR_TIME"]
PROBLEMS_FILENAME = "date_time_problems.csv"


# ---------------------------------------------------------------------------
# Config: window sizes and params.yaml
# ---------------------------------------------------------------------------
class WindowConfig:
    """
    Window settings, all in minutes.

    lead: the prediction is made `lead` minutes before the scheduled departure,
        so a flight only sees departures before (scheduled departure - lead).
    windows: sizes of the windows [cutoff - W, cutoff).
    trend: compares the last `trend` minutes with the `trend` minutes before.
    hist_window: the window that also gets the median / p90 / max statistics.
        Must be one of `windows`.
    """

    lead: int = FEATURE_DEFAULTS["lead_minutes"]
    windows: tuple = tuple(FEATURE_DEFAULTS["windows_minutes"])
    trend: int = FEATURE_DEFAULTS["trend_minutes"]
    hist_window: int = FEATURE_DEFAULTS["hist_window_minutes"]

    def __post_init__(self):
        if self.lead < 0:
            raise ValueError(f"lead must be >= 0, got {self.lead}")
        if self.trend <= 0:
            raise ValueError(f"trend must be > 0, got {self.trend}")
        if not self.windows or any(window <= 0 for window in self.windows):
            raise ValueError(f"windows must be positive minutes, got {self.windows}")
        if self.hist_window not in self.windows:
            raise ValueError(
                f"hist_window {self.hist_window} is not in windows {self.windows}"
            )


DEFAULT_WINDOW_CONFIG = WindowConfig()


def window_feature_names(cfg=DEFAULT_WINDOW_CONFIG):
    """Names of the window features, generated from the config (nothing hard-coded)."""
    names = []
    for window in cfg.windows:
        names += [
            f"ORIGIN_COUNT_{window}M",
            f"ORIGIN_MEAN_DELAY_{window}M",
            f"ORIGIN_DELAYED_SHARE_{window}M",
        ]
        if window == cfg.hist_window:
            names += [
                f"ORIGIN_MEDIAN_GROUP_{window}M",
                f"ORIGIN_P90_GROUP_{window}M",
                f"ORIGIN_SEVERE_SHARE_{window}M",
                f"ORIGIN_MAX_GROUP_{window}M",
            ]
    names.append(f"ORIGIN_TREND_{cfg.trend}M")
    return names


def feature_names(cfg=DEFAULT_WINDOW_CONFIG):
    """All feature names for a given window config."""
    return BUILDER_FEATURES + window_feature_names(cfg)


def load_features_params(path=PARAMS_PATH):
    """params.yaml -> the `features` section, with the defaults as a fallback."""
    path = Path(path)
    if not path.exists():
        return dict(FEATURE_DEFAULTS)
    data = yaml.safe_load(path.read_text()) or {}
    return {**FEATURE_DEFAULTS, **(data.get("features") or {})}


def window_config(params=None):
    """Build a WindowConfig from a params dict (loaded from params.yaml)."""
    params = load_features_params() if params is None else params
    return WindowConfig(
        lead=int(params["lead_minutes"]),
        windows=tuple(int(window) for window in params["windows_minutes"]),
        trend=int(params["trend_minutes"]),
        hist_window=int(params["hist_window_minutes"]),
    )


# ---------------------------------------------------------------------------
# Small helpers: times, text codes, frames
# ---------------------------------------------------------------------------


def valid_hhmm(values):
    """True where the value is a real HHMM time: 0-2400 and minutes 00-59."""
    hhmm = pd.to_numeric(values, errors="coerce")
    return (hhmm >= 0) & (hhmm <= 2400) & (hhmm % 100 < 60)


def hhmm_to_minutes(values):
    """
    input: 0-2359 integer or string, e.g. 0, 5, 30, 1234, 2359 (2400 = midnight)
    output: time in minutes; malformed times (e.g. 1275, 2500, "abc") -> NaN
    """
    hhmm = pd.to_numeric(values, errors="coerce").where(valid_hhmm(values))
    return (hhmm // 100 % 24) * 60 + hhmm % 100


def clean_code(values):
    """
    example: " aa " -> "AA", "jfk" -> "JFK"
    Missing and blank codes stay missing (they become UNKNOWN_CODE when encoded),
    so they never turn into the text "NAN".
    """
    cleaned = values.astype("string").str.strip().str.upper()
    cleaned = cleaned.mask(cleaned.fillna("") == "")
    return cleaned.astype(object).where(cleaned.notna(), np.nan)


def state_codes(flights, side):
    """
    ORIGIN_STATE_ABR / DEST_STATE_ABR, cleaned. A request that does not carry the
    column falls back to the state in `{side}_CITY_NAME`
    (e.g. "Allentown/Bethlehem/Easton, PA" -> "PA").
    """
    column = f"{side}_STATE_ABR"
    if column in flights:
        return clean_code(flights[column])
    city_names = flights[f"{side}_CITY_NAME"].astype("string")
    return clean_code(city_names.str.rsplit(", ", n=1).str[-1])


def as_frame(flights):
    """Single dict / list of dicts / DataFrame -> DataFrame with a 0..n-1 index."""
    if isinstance(flights, dict):
        flights = [flights]
    return pd.DataFrame(flights).reset_index(drop=True)


def departure_minutes(flights):
    """
    FL_DATE + CRS_DEP_TIME -> minutes since 1970-01-01 (local scheduled departure).
    One number per flight, so departures from different days sort correctly.
    NaN when the scheduled time is malformed.
    """
    dates = parse_flight_dates(flights[DATE_COLUMN])  # ISO or raw BTS, invalid -> error
    dep = hhmm_to_minutes(flights["CRS_DEP_TIME"])
    days = (dates - pd.Timestamp("1970-01-01")).dt.days
    return days * MINUTES_PER_DAY + dep


def departure_delay(flights):
    """Signed departure delay in minutes: negative = left early, positive = late."""
    if DEP_DELAY_COLUMN not in flights:
        raise ValueError(f"Need {DEP_DELAY_COLUMN!r} to time the departures")
    return pd.to_numeric(flights[DEP_DELAY_COLUMN], errors="coerce")


def delay_to_group(minutes):
    """Delay in minutes -> delay group (-2 = more than 15 min early ... 12 = 180+)."""
    return np.clip(np.floor(minutes / 15), DELAY_GROUPS[0], DELAY_GROUPS[-1])


# ---------------------------------------------------------------------------
# Input checks (run once in main, before building anything)
# ---------------------------------------------------------------------------


def date_time_problems(flights):
    """
    Rows with a malformed FL_DATE or scheduled time, plus a PROBLEM column saying why.
    Empty table = all dates and times are fine.
    """
    flights = pd.DataFrame(flights).reset_index(drop=True)

    # (mask of the bad rows, reason). The masks are cheap; the text of the reasons
    # is only built for the few bad rows, never for all 13M flights.
    checks = [
        (
            parse_flight_dates(flights[DATE_COLUMN], errors="coerce").isna(),
            f"{DATE_COLUMN} not YYYY-MM-DD or M/D/YYYY",
        )
    ]
    for column in TIME_COLUMNS:
        if column not in flights:
            continue
        hhmm = pd.to_numeric(flights[column], errors="coerce")
        checks += [
            (hhmm.isna(), f"{column} missing or not a number"),
            (hhmm.notna() & ((hhmm < 0) | (hhmm > 2400)), f"{column} outside 0-2400"),
            (
                hhmm.notna() & (hhmm >= 0) & (hhmm % 100 >= 60),
                f"{column} minutes >= 60",
            ),
        ]

    masks = [np.asarray(mask, dtype=bool) for mask, _ in checks]
    bad = np.logical_or.reduce(masks)
    columns = [c for c in [DATE_COLUMN, *TIME_COLUMNS] if c in flights]
    problems = flights.loc[bad, columns].copy()

    reasons = pd.Series("", index=problems.index)
    for mask, (_, message) in zip(masks, checks, strict=True):
        reasons[mask[bad]] += message + "; "
    problems["PROBLEM"] = reasons.str.rstrip("; ")
    return problems


def date_format_counts(values):
    """How many FL_DATE values are ISO, raw BTS, or invalid."""
    values = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(values):
        # Already parsed: there is no text format left to classify
        return {
            "datetime64 (already parsed)": int(values.notna().sum()),
            "invalid": int(values.isna().sum()),
        }
    iso = pd.to_datetime(
        values.astype(str).str.strip(), format="%Y-%m-%d", errors="coerce"
    ).notna()
    valid = parse_flight_dates(values, errors="coerce").notna()
    return {
        "ISO (YYYY-MM-DD)": int(iso.sum()),
        "raw BTS (M/D/YYYY 12:00:00 AM)": int((valid & ~iso).sum()),
        "invalid": int((~valid).sum()),
    }


def _require(mask, message, flights):
    """Raise with a count and a sample of the bad rows instead of a bare assert."""
    mask = np.asarray(mask, dtype=bool)
    if mask.all():
        return
    bad = flights.loc[~mask]
    raise ValueError(f"{message}: {len(bad):,} row(s), e.g.\n{bad.head(5)}")


def validate_inputs(f):
    """
    Check that the signed delay columns line up with the original ones. They were
    added after the rest of the file, so a misaligned join would silently shift
    every window. Checks:
    - CRS_DEP_TIME is a real departure time (0-2359)
    - DEP_DELAY has no missing values
    - DEP_DELAY and DEP_DELAY_GROUP describe the same departure
    - ARR_DELAY and ARR_DELAY_GROUP describe the same arrival
    - the label matches the ARR_DELAY_GROUP -> class mapping
    """
    _require(f["CRS_DEP_TIME"].between(0, 2359), "CRS_DEP_TIME outside 0-2359", f)

    delay = departure_delay(f)
    _require(delay.notna(), f"{DEP_DELAY_COLUMN} has missing values", f)

    # The signed minutes must fall in the row's own bucket, early flights included:
    # -30 min -> -2, -5 min -> -1. Otherwise the window timing (minutes) and the
    # delay histogram (groups) describe different departures.
    _require(
        delay_to_group(delay).to_numpy() == f[DELAY_GROUP_COLUMN].to_numpy("float64"),
        f"{DEP_DELAY_COLUMN} vs {DELAY_GROUP_COLUMN}",
        f,
    )
    _require(
        delay_to_group(f["ARR_DELAY"]).to_numpy()
        == f["ARR_DELAY_GROUP"].to_numpy("float64"),
        "ARR_DELAY vs ARR_DELAY_GROUP",
        f,
    )
    _require(
        f["ARR_DELAY_GROUP"].map(DELAY_CLASS_BY_GROUP).to_numpy()
        == f[TARGET_COLUMN].to_numpy(),
        f"{TARGET_COLUMN} does not match ARR_DELAY_GROUP",
        f,
    )


def feature_columns(table):
    """The feature columns of the output table (everything but ids, date, label)."""
    return [column for column in table.columns if column not in NON_FEATURE_COLUMNS]


def assert_no_leaks(columns):
    """Fail if a post-departure column or the label is among the features."""
    leaked = [column for column in columns if column.startswith(LEAKY_PREFIXES)]
    if leaked:
        raise ValueError(f"Post-departure column(s) among the features: {leaked}")


# ---------------------------------------------------------------------------
# Row-by-row features
# ---------------------------------------------------------------------------


def row_features(flights):
    """
    Row-by-row features + the cleaned text keys. No label needed, nothing learned.
    Leak columns (DEP_DELAY, DEP_DELAY_GROUP, ARR_DELAY_GROUP) are not used.
    """
    flights = as_frame(flights)
    dates = parse_flight_dates(flights[DATE_COLUMN])  # ISO or raw BTS, invalid -> error
    dep = hhmm_to_minutes(flights["CRS_DEP_TIME"])

    features = pd.DataFrame(index=flights.index)

    # Time of day: delays build up through the day
    # TODO: times are local to each airport, there is no timezone conversion yet.
    features["DEP_MINUTE"] = dep
    features["DEP_HOUR"] = dep // 60
    features["DEP_SIN"] = np.sin(2 * np.pi * dep / MINUTES_PER_DAY)
    features["DEP_COS"] = np.cos(2 * np.pi * dep / MINUTES_PER_DAY)

    # Careful with timezones!!!!
    # TODO: To discuss with the team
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
    features["ORIGIN_STATE"] = state_codes(flights, "ORIGIN")
    features["DEST_STATE"] = state_codes(flights, "DEST")
    return features


# ---------------------------------------------------------------------------
# Causal window features
#
# Idea: every departure of an airport is an event at its ACTUAL departure minute
# (scheduled + DEP_DELAY). For a flight with cutoff c, a window [c - W, c) holds
# the departures that were already known at c. Per origin the events are sorted
# once and turned into cumulative sums, so any window is two binary searches
# (searchsorted) and a subtraction, however many flights there are.
# ---------------------------------------------------------------------------


def group_index(values):
    """DEP_DELAY_GROUP values -> column index into DELAY_GROUPS (clipped)."""
    clipped = np.clip(values, DELAY_GROUPS[0], DELAY_GROUPS[-1])
    return (clipped - DELAY_GROUPS[0]).astype("int16")


def cumulative_histogram(event_groups, n_groups):
    """
    One row per event, one column per delay group, then cumulative over time.
    Histogram of any window = cumulative[high] - cumulative[low].
    """
    counts = np.zeros((len(event_groups) + 1, n_groups), dtype="int32")
    counts[np.arange(1, len(event_groups) + 1), event_groups] = 1
    return np.cumsum(counts, axis=0)


def group_at_rank(cumulative, rank):
    """Delay group of the rank-th smallest event (rank is 1-based, one per row)."""
    index = (cumulative < rank[:, None]).sum(axis=1)
    return DELAY_GROUPS[np.minimum(index, len(DELAY_GROUPS) - 1)]


def delay_group_stats(histogram):
    """
    Histogram of delay groups -> median, p90 and max delay group.
    Only order statistics live here; the mean and the shares come from the minutes
    in window_sums. Empty window -> NaN.
    """
    count = histogram.sum(axis=1).astype("int64")
    cumulative = np.cumsum(histogram, axis=1)

    # Average the two middle values when the count is even, like pandas' median
    median = (
        group_at_rank(cumulative, (count + 1) // 2)
        + group_at_rank(cumulative, count // 2 + 1)
    ) / 2.0
    # ceil(0.9 * count) in integer arithmetic, so there is no float rounding
    p90 = group_at_rank(cumulative, np.maximum((9 * count + 9) // 10, 1))
    highest = DELAY_GROUPS[
        len(DELAY_GROUPS) - 1 - np.argmax(histogram[:, ::-1] > 0, axis=1)
    ]

    stats = {"median": median, "p90": p90, "max": highest}
    empty = count == 0
    for name in stats:
        stats[name][empty] = np.nan
    return stats


@dataclass
class OriginEvents:
    """All departures of ONE origin, sorted by actual departure minute."""

    t: np.ndarray  # (n,)    actual departure minute, sorted
    cum_minutes: np.ndarray  # (n+1,)  cumulative clipped delay minutes, leading 0
    cum_delayed: np.ndarray  # (n+1,)  cumulative count of delay >= 15 min
    cum_severe: np.ndarray  # (n+1,)  cumulative count of delay >= 60 min
    cum_hist: np.ndarray  # (n+1,15) cumulative histogram of delay groups

    @classmethod
    def build(cls, t, delay_min, group_idx):
        """Inputs must already be sorted by t."""
        clipped = np.clip(delay_min, CLIP_MIN, CLIP_MAX).astype("float64")

        def cumulative(values):
            return np.concatenate(([0], np.cumsum(values)))

        return cls(
            t=t,
            cum_minutes=cumulative(clipped),
            cum_delayed=cumulative(delay_min >= DELAYED_MIN),
            cum_severe=cumulative(delay_min >= SEVERE_MIN),
            cum_hist=cumulative_histogram(group_idx, len(DELAY_GROUPS)),
        )


def window_sums(ev, lo, hi, own_t, own_min, own_group, with_hist=False):
    """
    Sums over the departures in [lo, hi), one value per query flight.

    ev: OriginEvents of the flight's origin.
    lo, hi: window edges of every query flight (arrays).
    own_t, own_min, own_group: the query flight's OWN actual departure minute,
        delay minutes and delay-group index. If its own departure falls inside its
        window it is subtracted again, so a flight never sees itself. This
        matters: more than half of the flights leave before their schedule.

    Returns (count, clipped minutes, delayed count, severe count, histogram).
    The histogram is only built when with_hist is True (else None).
    """
    start = np.searchsorted(ev.t, lo, side="left")
    stop = np.searchsorted(ev.t, hi, side="left")
    own = (own_t >= lo) & (own_t < hi)  # my own departure falls in my window

    n = (stop - start) - own
    minutes = (
        ev.cum_minutes[stop]
        - ev.cum_minutes[start]
        - own * np.clip(own_min, CLIP_MIN, CLIP_MAX)
    )
    delayed = (
        ev.cum_delayed[stop] - ev.cum_delayed[start] - own * (own_min >= DELAYED_MIN)
    )
    severe = ev.cum_severe[stop] - ev.cum_severe[start] - own * (own_min >= SEVERE_MIN)

    hist = None
    if with_hist:
        hist = ev.cum_hist[stop] - ev.cum_hist[start]
        rows = np.flatnonzero(own)
        hist[rows, own_group[rows]] -= 1
    return n, minutes, delayed, severe, hist


def safe_mean(total, n):
    """Mean over n events; NaN when the window is empty."""
    return total / np.where(n > 0, n, np.nan)


def origin_features(ev, cutoff, own_t, own_min, own_group, cfg):
    """
    All window features for the flights of ONE origin.
    cutoff, own_t, own_min, own_group: one value per flight (arrays).
    Returns {feature name: array}, with the names of window_feature_names(cfg).
    """
    out = {}
    for window in cfg.windows:
        with_hist = window == cfg.hist_window
        n, total, delayed, severe, hist = window_sums(
            ev, cutoff - window, cutoff, own_t, own_min, own_group, with_hist
        )
        out[f"ORIGIN_COUNT_{window}M"] = n
        out[f"ORIGIN_MEAN_DELAY_{window}M"] = safe_mean(total, n)
        out[f"ORIGIN_DELAYED_SHARE_{window}M"] = safe_mean(delayed, n)
        if with_hist:
            stats = delay_group_stats(hist)
            out[f"ORIGIN_MEDIAN_GROUP_{window}M"] = stats["median"]
            out[f"ORIGIN_P90_GROUP_{window}M"] = stats["p90"]
            out[f"ORIGIN_SEVERE_SHARE_{window}M"] = safe_mean(severe, n)
            out[f"ORIGIN_MAX_GROUP_{window}M"] = stats["max"]

    # Trend: mean delay of the last `trend` minutes minus the `trend` before.
    # NaN when either of the two windows is empty.
    t = cfg.trend
    n1, s1, *_ = window_sums(ev, cutoff - t, cutoff, own_t, own_min, own_group)
    n2, s2, *_ = window_sums(ev, cutoff - 2 * t, cutoff - t, own_t, own_min, own_group)
    out[f"ORIGIN_TREND_{t}M"] = safe_mean(s1, n1) - safe_mean(s2, n2)
    return out


def add_window_features(flights, cfg=DEFAULT_WINDOW_CONFIG):
    """
    Causal per-origin delay windows, one row per flight, same index as `flights`.

    flights: needs ORIGIN, FL_DATE, CRS_DEP_TIME, DEP_DELAY and DEP_DELAY_GROUP.
    A flight only sees departures with actual_dep in [cutoff - W, cutoff), where
    cutoff = scheduled departure - cfg.lead, and never its own departure.
    Needs no fit, since it only looks backwards. Flights with a missing ORIGIN
    keep NaN in every column.
    """
    flights = as_frame(flights)
    scheduled = departure_minutes(flights)
    delay = departure_delay(flights)
    group = pd.to_numeric(flights[DELAY_GROUP_COLUMN], errors="coerce")
    for name, values in (
        ("scheduled departure", scheduled),
        (DEP_DELAY_COLUMN, delay),
        (DELAY_GROUP_COLUMN, group),
    ):
        if values.isna().any():
            raise ValueError(f"{name} has missing or malformed values; run the checks")

    sched = scheduled.to_numpy(dtype="int64")
    delay = delay.to_numpy(dtype="float64")
    group = group_index(group.to_numpy(dtype="float64"))
    actual = sched + delay  # minute at which each flight really left

    result = {
        name: np.full(len(flights), np.nan, dtype="float32")
        for name in window_feature_names(cfg)
    }
    for rows in flights.groupby("ORIGIN", sort=False).indices.values():
        order = rows[np.argsort(actual[rows], kind="stable")]
        events = OriginEvents.build(actual[order], delay[order], group[order])
        features = origin_features(
            events,
            sched[order] - cfg.lead,
            actual[order],
            delay[order],
            group[order],
            cfg,
        )
        for name, values in features.items():
            result[name][order] = values  # write back by original position
    return pd.DataFrame(result, index=flights.index)


# ---------------------------------------------------------------------------
# Learned features: codes and airport traffic
# ---------------------------------------------------------------------------


class FlightFeatures(BaseEstimator, TransformerMixin):
    """
    fit:      encoder_      each categorical column -> integer, sorted alphabetically
                            so the codes are stable across runs
              traffic_      share of training flights per airport
              codes_        readable copy of the learned categories
    transform: all-numeric row features, traffic shares and categorical codes.
               Unseen text -> -1 and unseen airport -> traffic 0, so new
               airports/airlines (or missing codes) never fail inference.
               Missing values join the same -1 bucket.

    The window features are not part of transform: they need the departure
    history, so main() adds them with add_window_features().
    """

    def fit(self, X, y=None):
        flights = as_frame(X)
        rows = row_features(flights)

        # handle_unknown: an airline/airport first seen at inference time is encoded
        # as UNKNOWN_CODE instead of raising. Missing values join the same bucket.
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=UNKNOWN_CODE,
            encoded_missing_value=UNKNOWN_CODE,
            dtype=np.int16,
        ).fit(rows[CATEGORICAL_FEATURES])
        # Readable copy of what the encoder learned (handy for debugging/tests)
        self.codes_ = {
            column: {value: code for code, value in enumerate(categories)}
            for column, categories in zip(
                CATEGORICAL_FEATURES, self.encoder_.categories_, strict=True
            )
        }
        # share of training flights per airport: busy hubs vs small airports
        self.traffic_ = {
            side: rows[side].value_counts(normalize=True).to_dict()
            for side in ("ORIGIN", "DEST")
        }
        return self

    def transform(self, X):
        flights = as_frame(X)
        rows = row_features(flights)
        table = rows[ROW_FEATURES].astype("float32")
        for side in ("ORIGIN", "DEST"):
            table[f"{side}_TRAFFIC"] = (
                rows[side].map(self.traffic_[side]).fillna(0.0).astype("float32")
            )
        # Unseen/missing categories -> UNKNOWN_CODE (never an exception)
        table[CATEGORICAL_FEATURES] = self.encoder_.transform(
            rows[CATEGORICAL_FEATURES]
        )
        return table

    def get_feature_names_out(self, input_features=None):
        return np.asarray(BUILDER_FEATURES, dtype=object)


# ---------------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------------


def read_flights(path):
    """Read only the columns the feature builder needs (13M rows)."""
    available = set(pq.ParquetFile(path).schema.names)
    missing = [column for column in NEEDED_COLUMNS if column not in available]
    if missing:
        raise ValueError(f"{path} is missing required column(s): " + ", ".join(missing))
    return pd.read_parquet(path, columns=NEEDED_COLUMNS).reset_index(drop=True)


def main():
    # Import through the package -> the saved builder is able to load anywhere
    from src.features.build_features import FlightFeatures

    parser = argparse.ArgumentParser(
        description="Build numeric features for the flight delay classifier"
    )
    parser.add_argument("input_path", nargs="?", default=DEFAULT_INPUT_PATH)
    parser.add_argument("output_path", nargs="?", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    params = load_features_params()
    cfg = window_config(params)

    print(f"[1/5] Loading {args.input_path}")
    flights = read_flights(args.input_path)
    print(f"      {len(flights):,} flights")

    print("[2/5] Checking FL_DATE, scheduled times and delay columns")
    for name, count in date_format_counts(flights[DATE_COLUMN]).items():
        print(f"      FL_DATE {name}: {count:,}")
    problems = date_time_problems(flights)
    if not problems.empty:
        problems_path = output_path.parent / PROBLEMS_FILENAME
        problems.to_csv(problems_path, index_label="row")
        print(f"      {len(problems):,} flight(s) with malformed date/time, e.g.:")
        print(problems.head(10).to_string())
        sys.exit(
            f"Stopped: fix or remove these rows in preprocess. "
            f"Full list: {problems_path}"
        )
    validate_inputs(flights)
    print("      OK: dates, times and delay columns line up")

    dates = parse_flight_dates(flights[DATE_COLUMN])
    train_mask = dates < pd.Timestamp(params["train_end"])
    n_train = int(train_mask.sum())
    if n_train == 0:
        raise ValueError(
            f"No training flights before train_end={params['train_end']!r}"
        )

    print(f"[3/5] Fitting codes + traffic on {n_train:,} training flights")
    builder = FlightFeatures().fit(flights[train_mask])

    print("[4/5] Building row, traffic and window features")
    table = builder.transform(flights)
    table = pd.concat([table, add_window_features(flights, cfg)], axis=1)
    assert_no_leaks(feature_columns(table))
    table[FLIGHT_ID_COLUMN] = np.arange(len(flights), dtype="int64")
    table[DATE_COLUMN] = dates.to_numpy()
    table[TARGET_COLUMN] = flights[TARGET_COLUMN].to_numpy(dtype="int8")
    print(f"      {len(table):,} rows x {len(feature_columns(table))} features")

    print("[5/5] Saving")
    table.to_parquet(output_path, index=False)
    print(f"      {output_path}")
    builder_path = output_path.parent / BUILDER_FILENAME
    joblib.dump(builder, builder_path)
    print(f"      {builder_path}")


if __name__ == "__main__":
    main()
