"""Tests for the recency-weighted delay history (src/features/delay_history.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.features.delay_history import (
    GAP_FEATURE,
    HISTORY_DEFAULTS,
    HISTORY_FEATURES,
    KEYS,
    SEASONAL_KEYS,
    DelayHistoryFeatures,
    load_history_params,
)

HALF_LIFE, SEASONAL_HALF_LIFE, SMOOTHING = 5.0, 9.0, 7.0
LABEL_NAMES = {1: "on_time", 2: "moderate_delay", 3: "severe_delay"}


@pytest.fixture(scope="module")
def data():
    """2,000 random flights over ~2 years, few codes so every key has history."""
    rng = np.random.default_rng(0)
    n = 2000
    dates = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 700, n), "D")
    flights = pd.DataFrame(
        {
            "FL_DATE": dates.strftime("%Y-%m-%d"),
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "UA"], n),
            "ORIGIN": rng.choice(["JFK", "LAX", "ORD", "ATL"], n),
            "DEST": rng.choice(["JFK", "LAX", "ORD"], n),
            "CRS_DEP_TIME": rng.choice([600, 615, 1200, 1830], n),
            "CRS_ARR_TIME": rng.choice([900, 1430, 2100], n),
        }
    )
    labels = rng.choice([1, 1, 1, 2, 3], n)
    months = (dates.year * 12 + dates.month - 1).to_numpy()
    return flights, labels, months


def make(**overrides):
    params = {
        "half_life_months": HALF_LIFE,
        "seasonal_half_life_months": SEASONAL_HALF_LIFE,
        "smoothing": SMOOTHING,
        **overrides,
    }
    return DelayHistoryFeatures(**params)


def naive_rate(flights, labels, months, i, key, target, lag=1):
    """Slow reference: loop over the past flights of row i's key."""
    dep = flights["CRS_DEP_TIME"]
    parts = {
        "CARRIER": flights["OP_UNIQUE_CARRIER"],
        "ORIGIN": flights["ORIGIN"],
        "DEST": flights["DEST"],
        "DEP_MIN": dep,
        "DEP_HOUR": dep // 100,
        "ARR_HOUR": flights["CRS_ARR_TIME"] // 100,
        "MONTH": pd.Series(months % 12),
    }
    hit = (labels >= 2) if target == "DELAYED" else (labels == 3)
    visible = months <= months[i] - lag

    def weighted(mask, half_life):
        w = np.exp(-math.log(2) / half_life * (months[i] - months[mask]))
        return w.sum(), (w * hit[mask]).sum()

    total, hits = weighted(visible, HALF_LIFE)
    prior = hits / total if total else np.nan
    mask = visible.copy()
    for part in KEYS[key]:
        mask &= (parts[part] == parts[part][i]).to_numpy()
    half_life = SEASONAL_HALF_LIFE if key in SEASONAL_KEYS else HALF_LIFE
    n, k = weighted(mask, half_life)
    return (k + SMOOTHING * prior) / (n + SMOOTHING)


def test_matches_the_naive_reference(data):
    flights, labels, months = data
    out = make().fit(flights, labels).transform(flights)
    for i in np.random.default_rng(1).choice(len(flights), 60, replace=False):
        for key in KEYS:
            for target in ("DELAYED", "SEVERE"):
                expected = naive_rate(flights, labels, months, i, key, target)
                got = out[f"HIST_{target}_{key}"].iloc[i]
                assert got == pytest.approx(expected, rel=1e-5, nan_ok=True), (key, i)


def test_columns_and_dtypes(data):
    flights, labels, _ = data
    out = make().fit(flights, labels).transform(flights)
    assert list(out.columns) == HISTORY_FEATURES
    assert (out.dtypes == "float32").all()


def test_own_and_later_months_never_change_a_row(data):
    """Causality: relabelling month m and later leaves rows of month <= m unchanged."""
    flights, labels, months = data
    cut = months.max() - 3
    relabelled = labels.copy()
    later = months >= cut
    relabelled[later] = np.random.default_rng(2).choice([1, 2, 3], later.sum())
    a = make().fit(flights, labels).transform(flights)
    b = make().fit(flights, relabelled).transform(flights)
    keep = months <= cut
    np.testing.assert_allclose(a[keep].to_numpy(), b[keep].to_numpy())


def rates(frame):
    return frame.drop(columns=GAP_FEATURE)


def test_first_month_has_no_history(data):
    flights, labels, months = data
    out = make().fit(flights, labels).transform(flights)
    assert rates(out[months == months.min()]).isna().all().all()
    assert rates(out[months > months.min()]).notna().all().all()
    assert out[GAP_FEATURE].notna().all()


def test_lag_hides_more_months(data):
    flights, labels, months = data
    out = make(lag_months=3).fit(flights, labels).transform(flights)
    assert rates(out[months < months.min() + 3]).isna().all().all()
    assert (out[GAP_FEATURE] == 3).all()
    i = int(np.flatnonzero(months == months.max())[0])
    expected = naive_rate(flights, labels, months, i, "CARRIER", "DELAYED", lag=3)
    assert out["HIST_DELAYED_CARRIER"].iloc[i] == pytest.approx(expected, rel=1e-5)


def test_string_labels_give_the_same_features(data):
    flights, labels, _ = data
    names = pd.Series(labels).map(LABEL_NAMES)
    a = make().fit(flights, labels).transform(flights)
    b = make().fit(flights, names).transform(flights)
    pd.testing.assert_frame_equal(a, b)


def test_unseen_codes_fall_back_to_the_prior(data):
    flights, labels, _ = data
    history = make().fit(flights, labels)
    request = {
        "FL_DATE": "2024-06-01",
        "OP_UNIQUE_CARRIER": "ZZ",
        "ORIGIN": "JFK",
        "DEST": "XXX",
        "CRS_DEP_TIME": 600,
        "CRS_ARR_TIME": 900,
    }
    out = history.transform(request).iloc[0]
    assert out.notna().all()
    # Every key with an unseen part is exactly the prior: all equal to each other
    unseen = [k for k, parts in KEYS.items() if {"CARRIER", "DEST"} & set(parts)]
    assert out[[f"HIST_DELAYED_{k}" for k in unseen]].nunique() == 1
    assert out["HIST_DELAYED_ORIGIN"] != out["HIST_DELAYED_CARRIER"]


def test_stale_requests_still_use_the_last_history(data):
    """Far-future requests see the whole fitted history, closer to the prior."""
    flights, labels, _ = data
    history = make(smoothing=0.0).fit(flights, labels)
    request = flights.iloc[[0]].assign(FL_DATE="2030-01-01")
    out = history.transform(request)
    assert out.notna().all().all()


def test_single_request_matches_the_batch(data):
    flights, labels, _ = data
    history = make().fit(flights, labels)
    batch = history.transform(flights.iloc[:5])
    for i in range(5):
        single = history.transform(flights.iloc[i].to_dict())
        np.testing.assert_allclose(single.to_numpy()[0], batch.to_numpy()[i])


def test_fit_needs_labels(data):
    flights, _, _ = data
    with pytest.raises(ValueError):
        make().fit(flights, None)


def test_rejects_lag_zero(data):
    flights, labels, _ = data
    with pytest.raises(ValueError):
        make(lag_months=0).fit(flights, labels)


def test_load_history_params(tmp_path):
    assert load_history_params(tmp_path / "missing.yaml") == HISTORY_DEFAULTS
    path = tmp_path / "params.yaml"
    path.write_text("history:\n  half_life_months: 3\n")
    assert load_history_params(path)["half_life_months"] == 3
    path.write_text("history:\n  window: 3\n")
    with pytest.raises(ValueError):
        load_history_params(path)


# --- random training gaps --------------------------------------------------


def test_training_rows_get_random_gaps_in_range(data):
    flights, labels, months = data
    out = make(train_gap_max_months=12).fit_transform(flights, labels)
    gaps = out[GAP_FEATURE].to_numpy()
    assert gaps.min() >= 1 and gaps.max() <= 12
    assert len(np.unique(gaps)) == 12  # really random, not one fixed gap
    # Never so large that a row sees no month at all
    assert (gaps <= np.maximum(months - months.min(), 1)).all()
    assert rates(out[months > months.min()]).notna().all().all()


def test_each_training_row_matches_the_reference_at_its_own_gap(data):
    flights, labels, months = data
    out = make(train_gap_max_months=12).fit_transform(flights, labels)
    for i in np.random.default_rng(3).choice(len(flights), 40, replace=False):
        gap = int(out[GAP_FEATURE].iloc[i])
        for key in ("CARRIER", "CARRIER_ORIGIN", "DEST_HOUR", "ORIGIN_MONTH"):
            expected = naive_rate(flights, labels, months, i, key, "DELAYED", lag=gap)
            got = out[f"HIST_DELAYED_{key}"].iloc[i]
            assert got == pytest.approx(expected, rel=1e-5, nan_ok=True), (key, i)


def test_training_gaps_are_reproducible(data):
    flights, labels, _ = data
    a = make(train_gap_max_months=12, random_state=7).fit_transform(flights, labels)
    b = make(train_gap_max_months=12, random_state=7).fit_transform(flights, labels)
    c = make(train_gap_max_months=12, random_state=8).fit_transform(flights, labels)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_gap_max_equal_to_lag_turns_random_gaps_off(data):
    flights, labels, _ = data
    history = make(train_gap_max_months=1)
    a = history.fit_transform(flights, labels)
    pd.testing.assert_frame_equal(a, history.transform(flights))


def test_gap_max_below_lag_means_no_random_gap(data):
    flights, labels, _ = data
    history = make(lag_months=3, train_gap_max_months=1)
    a = history.fit_transform(flights, labels)
    pd.testing.assert_frame_equal(a, history.transform(flights))
    assert (a[GAP_FEATURE] == 3).all()


def test_inference_gap_counts_months_since_the_newest_history(data):
    flights, labels, months = data
    history = make().fit(flights, labels)
    newest = int(months.max())
    request = flights.iloc[[0]].assign(FL_DATE="2024-06-15")
    gap = 2024 * 12 + 5 - newest
    assert history.transform(request)[GAP_FEATURE].iloc[0] == gap
