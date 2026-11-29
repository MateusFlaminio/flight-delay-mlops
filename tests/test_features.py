import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.data.preprocess import REQUIRED_RAW_COLUMNS, TARGET_COLUMN, preprocess_file
from src.features import build_features
from src.features.build_features import (
    BUILDER_FEATURES,
    BUILDER_FILENAME,
    CATEGORICAL_FEATURES,
    CLIP_MAX,
    CLIP_MIN,
    DATE_COLUMN,
    DELAY_GROUP_COLUMN,
    DELAYED_MIN,
    FEATURE_DEFAULTS,
    FLIGHT_ID_COLUMN,
    PROBLEMS_FILENAME,
    ROW_FEATURES,
    SEVERE_MIN,
    TRAFFIC_FEATURES,
    UNKNOWN_CODE,
    FlightFeatures,
    WindowConfig,
    add_window_features,
    clean_code,
    date_format_counts,
    date_time_problems,
    departure_delay,
    departure_minutes,
    feature_names,
    hhmm_to_minutes,
    load_features_params,
    state_codes,
    validate_inputs,
    window_config,
    window_feature_names,
)

LEAK_COLUMNS = [
    "DEP_DELAY",
    "DEP_DELAY_GROUP",
    "ARR_DELAY",
    "ARR_DELAY_GROUP",
]


@pytest.fixture
def flights():
    """Three clean flights, as they come out of preprocess.py."""
    return pd.DataFrame(
        {
            "FL_DATE": ["2022-01-01", "2022-06-15", "2022-12-31"],
            "OP_UNIQUE_CARRIER": ["AA", "DL", "AA"],
            "ORIGIN": ["JFK", "LAX", "JFK"],
            "ORIGIN_CITY_NAME": ["New York, NY", "Los Angeles, CA", "New York, NY"],
            "ORIGIN_STATE_ABR": ["NY", "CA", "NY"],
            "DEST": ["LAX", "JFK", "SFO"],
            "DEST_CITY_NAME": ["Los Angeles, CA", "New York, NY", "San Francisco, CA"],
            "DEST_STATE_ABR": ["CA", "NY", "CA"],
            "CRS_DEP_TIME": [0, 930, 2359],
            "CRS_ARR_TIME": [1200, 1230, 2359],
            "DISTANCE": [2475.0, 2475.0, 2586.0],
            "DEP_DELAY": [0.0, 20.0, -20.0],
            "DEP_DELAY_GROUP": [0.0, 1.0, -2.0],
            "ARR_DELAY": [0.0, 65.0, -10.0],
            "ARR_DELAY_GROUP": [0.0, 4.0, -1.0],
            TARGET_COLUMN: [1, 3, 1],
        }
    )


@pytest.fixture
def unseen_flight():
    """Carrier, origin and destination not in training data."""
    return {
        "FL_DATE": "2023-03-10",
        "OP_UNIQUE_CARRIER": "UA",
        "ORIGIN": "ORD",
        "ORIGIN_CITY_NAME": "Chicago, IL",
        "DEST": "MIA",
        "DEST_CITY_NAME": "Miami, FL",
        "CRS_DEP_TIME": 1200,
        "DISTANCE": 1197.0,
    }


@pytest.fixture
def builder(flights):
    return FlightFeatures().fit(flights)


def minutes_to_hhmm(minutes):
    """570 -> 930 (09:30), for building CRS_DEP_TIME values in tests."""
    return int(minutes) // 60 * 100 + int(minutes) % 60


def delay_group(delay):
    return float(np.clip(np.floor(delay / 15), -2, 12))


def make_flights(records):
    """Tiny consistent dataset: one row per {sched, delay, date?, origin?}."""
    rows = []
    for flight_id, record in enumerate(records):
        delay = record["delay"]
        rows.append(
            {
                "FL_DATE": record.get("date", "2022-01-03"),
                "OP_UNIQUE_CARRIER": "AA",
                "ORIGIN": record.get("origin", "JFK"),
                "ORIGIN_STATE_ABR": "NY",
                "DEST": "LAX",
                "DEST_STATE_ABR": "CA",
                "CRS_DEP_TIME": minutes_to_hhmm(record["sched"]),
                "DISTANCE": 2475.0,
                "DEP_DELAY": float(delay),
                DELAY_GROUP_COLUMN: delay_group(delay),
                TARGET_COLUMN: 1,
                FLIGHT_ID_COLUMN: flight_id,
            }
        )
    return pd.DataFrame(rows)


def naive_window(frame, row, cfg, window):
    """Count, clipped mean, delayed share and severe share, by brute force."""
    sched = departure_minutes(frame).to_numpy()
    delay = departure_delay(frame).to_numpy()
    actual = sched + delay
    cutoff = sched[row] - cfg.lead
    mask = frame["ORIGIN"].to_numpy() == frame["ORIGIN"].iloc[row]
    mask &= (actual >= cutoff - window) & (actual < cutoff)
    mask[row] = False
    values = delay[mask]
    n = int(mask.sum())
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    clipped = np.clip(values, CLIP_MIN, CLIP_MAX)
    return (
        n,
        float(clipped.mean()),
        float((values >= DELAYED_MIN).mean()),
        float((values >= SEVERE_MIN).mean()),
    )


# --- helper functions -------------------------------------------------------


@pytest.mark.parametrize(
    "hhmm, minutes",
    [(0, 0), (5, 5), (30, 30), (930, 570), (1234, 754), (2359, 1439), ("0930", 570)],
)
def test_hhmm_to_minutes(hhmm, minutes):
    assert hhmm_to_minutes(pd.Series([hhmm])).iloc[0] == minutes


def test_hhmm_to_minutes_wraps_2400_to_midnight():
    assert hhmm_to_minutes(pd.Series([2400])).iloc[0] == 0


def test_hhmm_to_minutes_invalid_is_nan():
    assert np.isnan(hhmm_to_minutes(pd.Series(["abc"])).iloc[0])


def test_state_codes_read_the_abbreviation_column():
    frame = pd.DataFrame({"ORIGIN_STATE_ABR": ["ny ", "ca"]})
    assert state_codes(frame, "ORIGIN").tolist() == ["NY", "CA"]


def test_state_codes_fall_back_to_the_city_name():
    frame = pd.DataFrame(
        {"ORIGIN_CITY_NAME": ["Allentown/Bethlehem/Easton, PA", "New York, NY"]}
    )
    assert state_codes(frame, "ORIGIN").tolist() == ["PA", "NY"]


def test_clean_code():
    assert clean_code(pd.Series([" aa ", "jfk"])).tolist() == ["AA", "JFK"]


def test_clean_code_keeps_missing_missing():
    """Regression: NaN used to become the text 'NAN'."""
    assert pd.isna(clean_code(pd.Series([None])).iloc[0])


def test_departure_delay_keeps_early_flights_negative():
    frame = make_flights(
        [
            {"sched": 600, "delay": -20},
            {"sched": 600, "delay": 0},
            {"sched": 600, "delay": 20},
        ]
    )

    assert departure_delay(frame).tolist() == [-20.0, 0.0, 20.0]


def test_validate_inputs_accepts_consistent_flights(flights):
    validate_inputs(flights)


def test_validate_inputs_reports_misaligned_delay(flights):
    broken = flights.copy()
    broken.loc[1, "DEP_DELAY"] = 99.0

    with pytest.raises(ValueError, match="DEP_DELAY"):
        validate_inputs(broken)


# --- output schema ----------------------------------------------------------


def test_transform_returns_builder_features_in_order(builder, flights):
    table = builder.transform(flights)
    assert list(table.columns) == BUILDER_FEATURES
    assert list(builder.get_feature_names_out()) == BUILDER_FEATURES
    assert len(table) == len(flights)


def test_feature_names_add_the_window_features():
    assert feature_names() == BUILDER_FEATURES + window_feature_names()


def test_transform_dtypes_are_numeric(builder, flights):
    table = builder.transform(flights)
    for column in ROW_FEATURES + TRAFFIC_FEATURES:
        assert table[column].dtype == np.float32, column
    for column in CATEGORICAL_FEATURES:
        assert table[column].dtype == np.int16, column


# --- data leakage -----------------------------------------------------------


def test_no_leakage_columns_in_output(builder, flights):
    table = builder.transform(flights)
    for column in LEAK_COLUMNS + [TARGET_COLUMN, DATE_COLUMN]:
        assert column not in table.columns


def test_no_leak_columns_among_the_features():
    for name in feature_names():
        assert not name.startswith(("DEP_DELAY", "ARR_DELAY")), name
        assert name not in {TARGET_COLUMN, DATE_COLUMN}, name


def test_output_does_not_depend_on_leak_columns(builder, flights):
    """Changing post-departure info or the label must not change the features."""
    tampered = flights.copy()
    tampered[LEAK_COLUMNS] = 99.0
    tampered[TARGET_COLUMN] = 0
    pd.testing.assert_frame_equal(
        builder.transform(flights), builder.transform(tampered)
    )


def test_transform_works_without_leak_columns(builder, flights):
    """At inference time (API) the leak columns and the label do not exist."""
    request = flights.drop(columns=LEAK_COLUMNS + [TARGET_COLUMN])
    pd.testing.assert_frame_equal(
        builder.transform(flights), builder.transform(request)
    )


# --- learned state (fit) ----------------------------------------------------


def test_codes_are_sorted_alphabetically(builder):
    assert builder.codes_["ORIGIN"] == {"JFK": 0, "LAX": 1}
    assert builder.codes_["DEST"] == {"JFK": 0, "LAX": 1, "SFO": 2}
    assert builder.codes_["OP_UNIQUE_CARRIER"] == {"AA": 0, "DL": 1}
    assert builder.codes_["DEST_STATE"] == {"CA": 0, "NY": 1}
    assert builder.codes_["ORIGIN_STATE"] == {"CA": 0, "NY": 1}


def test_traffic_shares(builder):
    assert builder.traffic_["ORIGIN"] == pytest.approx({"JFK": 2 / 3, "LAX": 1 / 3})
    for side in ("ORIGIN", "DEST"):
        assert sum(builder.traffic_[side].values()) == pytest.approx(1.0)


def test_unseen_categories_get_fallback_values(builder, unseen_flight):
    row = builder.transform([unseen_flight]).iloc[0]
    for column in CATEGORICAL_FEATURES:
        assert row[column] == UNKNOWN_CODE, column
    assert row["ORIGIN_TRAFFIC"] == 0.0
    assert row["DEST_TRAFFIC"] == 0.0


def test_state_falls_back_to_the_city_name(builder, unseen_flight):
    """API requests only carry the city name, not the state abbreviation."""
    row = builder.transform([unseen_flight]).iloc[0]
    assert row["ORIGIN_STATE"] == UNKNOWN_CODE  # IL was never in training
    assert row["DEST_STATE"] == UNKNOWN_CODE  # FL was never in training


def test_unseen_categories_do_not_change_what_fit_learned(
    builder, flights, unseen_flight
):
    """Transform never learns: a new airline/airport must not renumber known ones."""
    learned = {column: dict(codes) for column, codes in builder.codes_.items()}

    builder.transform([unseen_flight])

    assert builder.codes_ == learned
    row = builder.transform(flights).iloc[0]
    assert row["ORIGIN"] == learned["ORIGIN"]["JFK"]


def test_casing_and_whitespace_are_not_new_categories(builder, flights):
    """Regression: ' aa ' / 'jfk ' used to become unknown codes."""
    messy = flights.assign(
        OP_UNIQUE_CARRIER=[" aa ", "dl", "Aa"],
        ORIGIN=["jfk ", " lax", "JFK"],
    )
    pd.testing.assert_frame_equal(builder.transform(messy), builder.transform(flights))


def test_missing_categorical_values_are_unknown(builder, flights):
    """A missing carrier/airport/state in a request is the unknown bucket."""
    missing = flights.copy()
    missing.loc[0, "ORIGIN"] = None
    missing.loc[0, "OP_UNIQUE_CARRIER"] = None
    missing.loc[0, "ORIGIN_STATE_ABR"] = None

    row = builder.transform(missing).iloc[0]

    assert row["ORIGIN"] == UNKNOWN_CODE
    assert row["OP_UNIQUE_CARRIER"] == UNKNOWN_CODE
    assert row["ORIGIN_STATE"] == UNKNOWN_CODE
    assert row["ORIGIN_TRAFFIC"] == 0.0


def test_pipeline_predicts_unseen_categories_end_to_end(flights, unseen_flight):
    pipeline = Pipeline([("features", FlightFeatures()), ("model", DummyClassifier())])
    pipeline.fit(flights, flights[TARGET_COLUMN])
    assert len(pipeline.predict(pd.DataFrame([unseen_flight]))) == 1


def test_fit_does_not_need_post_departure_columns(flights):
    """With reputation and the old window history gone, fit only needs row data."""
    request = flights.drop(columns=LEAK_COLUMNS + [TARGET_COLUMN])
    builder = FlightFeatures().fit(request)
    pd.testing.assert_frame_equal(
        builder.transform(request), builder.transform(flights)
    )


# --- row features -----------------------------------------------------------


def test_row_feature_values(builder, flights):
    row = builder.transform(flights).iloc[1]  # 2022-06-15, 09:30
    assert row["DEP_MINUTE"] == 570
    assert row["DEP_HOUR"] == 9
    assert row["DAY"] == 15
    assert row["MONTH"] == 6
    assert row["DISTANCE"] == 2475.0


def test_cyclic_encoding_at_start_of_cycle(builder, flights):
    row = builder.transform(flights).iloc[0]  # 2022-01-01, 00:00
    for prefix in ("DEP", "DAY", "MONTH"):
        assert row[f"{prefix}_SIN"] == pytest.approx(0.0, abs=1e-6)
        assert row[f"{prefix}_COS"] == pytest.approx(1.0, abs=1e-6)


def test_cyclic_encoding_is_on_unit_circle(builder, flights):
    table = builder.transform(flights)
    for prefix in ("DEP", "DAY", "MONTH"):
        radius = table[f"{prefix}_SIN"] ** 2 + table[f"{prefix}_COS"] ** 2
        np.testing.assert_allclose(radius, 1.0, rtol=1e-5)


def test_row_order_kept_with_custom_index(builder, flights):
    shuffled = flights.iloc[[2, 0, 1]].set_index(pd.Index([30, 10, 20]))
    expected = builder.transform(flights).iloc[[2, 0, 1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(builder.transform(shuffled), expected)


# --- single API request -----------------------------------------------------


def test_transform_single_dict_and_list_of_one(builder, flights):
    request = flights.drop(columns=LEAK_COLUMNS + [TARGET_COLUMN]).iloc[0].to_dict()
    from_dict = builder.transform(request)
    from_list = builder.transform([request])
    assert len(from_dict) == 1
    pd.testing.assert_frame_equal(from_dict, from_list)
    pd.testing.assert_frame_equal(from_dict, builder.transform(flights).iloc[[0]])


# --- persistence and pipeline -----------------------------------------------


def test_joblib_round_trip(builder, flights, unseen_flight, tmp_path):
    path = tmp_path / BUILDER_FILENAME
    joblib.dump(builder, path)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(loaded.transform(flights), builder.transform(flights))
    pd.testing.assert_frame_equal(
        loaded.transform([unseen_flight]), builder.transform([unseen_flight])
    )


def test_works_as_first_step_of_pipeline(flights):
    pipeline = Pipeline([("features", FlightFeatures()), ("model", DummyClassifier())])
    pipeline.fit(flights, flights[TARGET_COLUMN])
    assert len(pipeline.predict(flights)) == len(flights)


# --- window features --------------------------------------------------------


def test_window_feature_names_follow_the_config():
    cfg = WindowConfig(short_window=30, long_window=120, trend=45)
    assert window_feature_names(cfg) == [
        "ORIGIN_COUNT_30M",
        "ORIGIN_MEAN_DELAY_30M",
        "ORIGIN_MEAN_DELAY_120M",
        "ORIGIN_DELAYED_SHARE_120M",
        "ORIGIN_SEVERE_SHARE_120M",
        "ORIGIN_TREND_45M",
    ]


def test_short_window_must_be_below_the_long_window():
    with pytest.raises(ValueError, match="short_window"):
        WindowConfig(short_window=120, long_window=120)


def test_window_config_rejects_non_positive_sizes():
    with pytest.raises(ValueError, match="short_window"):
        WindowConfig(short_window=0, long_window=120)
    with pytest.raises(ValueError, match="trend"):
        WindowConfig(trend=0)
    with pytest.raises(ValueError, match="lead"):
        WindowConfig(lead=-1)


def test_self_exclusion_hand_made_case():
    """A leaves 20 min early, B leaves 5 min late; both scheduled at 10:00."""
    frame = make_flights(
        [
            {"sched": 600, "delay": -20},  # A: actual 09:40
            {"sched": 600, "delay": 5},  # B: actual 10:05
        ]
    )
    cfg = WindowConfig(short_window=30, long_window=120, trend=30)

    table = add_window_features(frame, cfg)

    assert table["ORIGIN_COUNT_30M"].tolist() == [0, 1]
    assert np.isnan(table["ORIGIN_MEAN_DELAY_30M"].iloc[0])
    assert table["ORIGIN_MEAN_DELAY_30M"].iloc[1] == pytest.approx(-15.0)


def test_self_exclusion_with_lead():
    """A left 45 min early; with lead 30 its own departure is inside the window."""
    frame = make_flights([{"sched": 600, "delay": -45}])
    cfg = WindowConfig(lead=30, short_window=30, long_window=120, trend=30)

    table = add_window_features(frame, cfg)

    assert table["ORIGIN_COUNT_30M"].iloc[0] == 0


def test_scheduled_before_but_actual_after_the_cutoff_is_not_counted():
    frame = make_flights(
        [
            {"sched": 540, "delay": 90},  # scheduled 09:00, actual 10:30
            {"sched": 600, "delay": 0},  # cutoff 10:00
        ]
    )

    table = add_window_features(frame)

    assert table["ORIGIN_COUNT_60M"].tolist() == [0, 0]


def test_window_crosses_midnight():
    frame = make_flights(
        [
            {"date": "2022-01-03", "sched": 1430, "delay": 5},  # 23:50 -> 23:55
            {"date": "2022-01-04", "sched": 10, "delay": 0},  # 00:10
        ]
    )
    cfg = WindowConfig(short_window=30, long_window=120, trend=30)

    table = add_window_features(frame, cfg)

    assert table["ORIGIN_COUNT_30M"].tolist() == [0, 1]
    assert table["ORIGIN_MEAN_DELAY_30M"].iloc[1] == pytest.approx(5.0)


def test_start_of_data_has_empty_windows():
    frame = make_flights([{"sched": 600, "delay": 0}])

    table = add_window_features(frame)

    assert table["ORIGIN_COUNT_60M"].iloc[0] == 0
    for name in window_feature_names():
        if "COUNT" not in name:
            assert np.isnan(table[name].iloc[0]), name


def test_window_features_match_the_naive_reference():
    frame = make_flights(
        [
            {"origin": "JFK", "sched": 540, "delay": -20},
            {"origin": "JFK", "sched": 600, "delay": 20},
            {"origin": "JFK", "sched": 660, "delay": 90},
            {"origin": "LAX", "sched": 570, "delay": 0},
            {"origin": "LAX", "sched": 630, "delay": 35},
            {"origin": "ORD", "sched": 615, "delay": -5},
            {"origin": "ORD", "sched": 700, "delay": 200},
        ]
    )
    cfg = WindowConfig()

    table = add_window_features(frame, cfg)

    for row in range(len(frame)):
        count, mean, _, _ = naive_window(frame, row, cfg, cfg.short_window)
        assert table[f"ORIGIN_COUNT_{cfg.short_window}M"].iloc[row] == count
        if count:
            assert table[f"ORIGIN_MEAN_DELAY_{cfg.short_window}M"].iloc[
                row
            ] == pytest.approx(mean)
        else:
            assert np.isnan(table[f"ORIGIN_MEAN_DELAY_{cfg.short_window}M"].iloc[row])

        count, mean, delayed, severe = naive_window(frame, row, cfg, cfg.long_window)
        if count:
            assert table[f"ORIGIN_MEAN_DELAY_{cfg.long_window}M"].iloc[
                row
            ] == pytest.approx(mean)
            assert table[f"ORIGIN_DELAYED_SHARE_{cfg.long_window}M"].iloc[
                row
            ] == pytest.approx(delayed)
            assert table[f"ORIGIN_SEVERE_SHARE_{cfg.long_window}M"].iloc[
                row
            ] == pytest.approx(severe)
        else:
            for prefix in ("MEAN_DELAY", "DELAYED_SHARE", "SEVERE_SHARE"):
                assert np.isnan(table[f"ORIGIN_{prefix}_{cfg.long_window}M"].iloc[row])


def test_future_departures_do_not_change_a_row():
    frame = make_flights(
        [
            {"origin": "JFK", "sched": 540, "delay": -20},
            {"origin": "JFK", "sched": 600, "delay": 20},
            {"origin": "JFK", "sched": 660, "delay": 90},
            {"origin": "LAX", "sched": 570, "delay": 0},
            {"origin": "LAX", "sched": 630, "delay": 35},
        ]
    )
    cfg = WindowConfig()
    full = add_window_features(frame, cfg)

    sched = departure_minutes(frame).to_numpy()
    actual = sched + departure_delay(frame).to_numpy()
    names = window_feature_names(cfg)
    for row in (1, 3):
        cutoff = sched[row] - cfg.lead
        future = actual >= cutoff
        future[row] = False  # keep the flight being scored
        reduced = frame.loc[~future].reset_index(drop=True)
        reduced_features = add_window_features(reduced, cfg)
        reduced_features[FLIGHT_ID_COLUMN] = reduced[FLIGHT_ID_COLUMN]
        flight_id = frame.loc[row, FLIGHT_ID_COLUMN]
        got = reduced_features.loc[
            reduced_features[FLIGHT_ID_COLUMN] == flight_id, names
        ]
        expected = full.iloc[[row]][names]
        pd.testing.assert_frame_equal(
            got.reset_index(drop=True), expected.reset_index(drop=True)
        )


def test_shuffling_the_rows_gives_the_same_features():
    frame = make_flights(
        [
            {"origin": "JFK", "sched": 540, "delay": -20},
            {"origin": "JFK", "sched": 600, "delay": 20},
            {"origin": "LAX", "sched": 570, "delay": 0},
            {"origin": "LAX", "sched": 630, "delay": 35},
        ]
    )
    cfg = WindowConfig()

    expected = add_window_features(frame, cfg)
    expected[FLIGHT_ID_COLUMN] = frame[FLIGHT_ID_COLUMN]

    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    got = add_window_features(shuffled, cfg)
    got[FLIGHT_ID_COLUMN] = shuffled[FLIGHT_ID_COLUMN]

    pd.testing.assert_frame_equal(
        got.sort_values(FLIGHT_ID_COLUMN).reset_index(drop=True),
        expected.sort_values(FLIGHT_ID_COLUMN).reset_index(drop=True),
    )


def test_lead_moves_the_cutoff_earlier():
    """B (10:00 + 20) sees A (09:00 - 20) only when the cutoff is 09:00."""
    frame = make_flights(
        [
            {"origin": "JFK", "sched": 540, "delay": -20},  # actual 08:40
            {"origin": "JFK", "sched": 600, "delay": 20},  # actual 10:20
        ]
    )
    cfg = WindowConfig(lead=60, short_window=30, long_window=120, trend=30)

    table = add_window_features(frame, cfg)

    # B's window is [08:30, 09:00), so it contains A's 08:40 departure.
    assert table["ORIGIN_COUNT_30M"].tolist() == [0, 1]
    assert table["ORIGIN_MEAN_DELAY_30M"].iloc[1] == pytest.approx(-15.0)

    later = add_window_features(
        frame, WindowConfig(lead=0, short_window=30, long_window=120, trend=30)
    )
    assert later["ORIGIN_COUNT_30M"].tolist() == [0, 0]


def test_window_features_do_not_need_the_delay_group_column():
    """DEP_DELAY_GROUP is only an input check; the windows use the signed minutes."""
    frame = make_flights(
        [
            {"origin": "JFK", "sched": 540, "delay": -20},
            {"origin": "JFK", "sched": 600, "delay": 20},
        ]
    )

    pd.testing.assert_frame_equal(
        add_window_features(frame),
        add_window_features(frame.drop(columns=[DELAY_GROUP_COLUMN])),
    )


# --- config (params.yaml) ---------------------------------------------------


def test_load_features_params_defaults_without_a_file(tmp_path):
    assert load_features_params(tmp_path / "missing.yaml") == FEATURE_DEFAULTS


def test_load_features_params_overrides_the_defaults(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text(
        "features:\n  short_window_minutes: 30\n  long_window_minutes: 90\n"
    )

    params = load_features_params(path)

    assert params["short_window_minutes"] == 30
    assert params["long_window_minutes"] == 90
    assert params["trend_minutes"] == FEATURE_DEFAULTS["trend_minutes"]


def test_load_features_params_rejects_the_old_window_keys(tmp_path):
    """The replaced windows_minutes / hist_window_minutes must fail, not be ignored."""
    path = tmp_path / "params.yaml"
    path.write_text(
        "features:\n  windows_minutes: [30, 120]\n  hist_window_minutes: 120\n"
    )

    with pytest.raises(ValueError, match="windows_minutes"):
        load_features_params(path)


def test_window_config_reads_the_params_dict():
    cfg = window_config(
        {
            "lead_minutes": 30,
            "short_window_minutes": 45,
            "long_window_minutes": 180,
            "trend_minutes": 15,
            "train_end": "2023-07-01",
        }
    )

    assert cfg == WindowConfig(lead=30, short_window=45, long_window=180, trend=15)


# --- CLI (main) -------------------------------------------------------------


def test_main_writes_features_and_builder(flights, tmp_path, monkeypatch):
    input_path = tmp_path / "flights_clean.parquet"
    output_path = tmp_path / "out" / "features.parquet"
    flights.to_parquet(input_path, index=False)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(input_path), str(output_path)]
    )

    build_features.main()

    table = pd.read_parquet(output_path)
    assert list(table.columns) == feature_names() + [
        FLIGHT_ID_COLUMN,
        DATE_COLUMN,
        TARGET_COLUMN,
    ]
    assert len(table) == len(flights)
    assert table[TARGET_COLUMN].tolist() == flights[TARGET_COLUMN].tolist()
    assert table[FLIGHT_ID_COLUMN].tolist() == [0, 1, 2]
    assert pd.api.types.is_datetime64_any_dtype(table[DATE_COLUMN])
    assert not (output_path.parent / PROBLEMS_FILENAME).exists()

    loaded = joblib.load(output_path.parent / BUILDER_FILENAME)
    assert isinstance(loaded, FlightFeatures)
    pd.testing.assert_frame_equal(
        loaded.transform(flights), FlightFeatures().fit(flights).transform(flights)
    )


# --- raw BTS date format ----------------------------------------------------


def to_bts_dates(flights):
    """Same flights, FL_DATE written like the raw BTS export: '1/3/2022 12:00:00 AM'."""
    raw = flights.copy()
    dates = pd.to_datetime(raw["FL_DATE"])
    raw["FL_DATE"] = [f"{d.month}/{d.day}/{d.year} 12:00:00 AM" for d in dates]
    return raw


def test_bts_date_format_gives_same_features(builder, flights):
    """Regression: BTS dates used to become NaN in DAY/MONTH and their sin/cos."""
    table = builder.transform(to_bts_dates(flights))
    assert not table.isna().any().any()
    pd.testing.assert_frame_equal(table, builder.transform(flights))


def test_invalid_date_raises_instead_of_nan(builder, flights):
    broken = flights.copy()
    broken.loc[1, "FL_DATE"] = "not a date"
    with pytest.raises(ValueError, match="invalid date"):
        builder.transform(broken)


def test_raw_csv_to_features_end_to_end(flights, tmp_path, monkeypatch):
    """raw BTS csv -> preprocess.py -> build_features.py, no notebook involved.

    preprocess keeps the signed DEP_DELAY, so this also covers the raw csv ->
    clean parquet -> features path and the train-split fit.
    """
    raw = to_bts_dates(flights)
    raw["DAY_OF_WEEK"] = 1
    raw["CRS_ARR_TIME"] = 1200
    raw["CANCELLED"] = 0.0
    raw["DIVERTED"] = 0.0
    raw_path = tmp_path / "raw.csv"
    raw[list(REQUIRED_RAW_COLUMNS)].to_csv(raw_path, index=False)

    clean_path = tmp_path / "flights_clean.parquet"
    features_path = tmp_path / "features.parquet"
    preprocess_file(raw_path, clean_path)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(clean_path), str(features_path)]
    )
    build_features.main()

    table = pd.read_parquet(features_path)
    assert len(table) == len(flights)
    assert not table[BUILDER_FEATURES].isna().any().any()
    assert table[DATE_COLUMN].tolist() == pd.to_datetime(flights["FL_DATE"]).tolist()


# --- date / time checks -----------------------------------------------------


@pytest.mark.parametrize("bad", [1275, 2500, -5, "abc", None])
def test_hhmm_to_minutes_malformed_is_nan(bad):
    """1275 used to become 12:75 -> 13:15 silently."""
    assert np.isnan(hhmm_to_minutes(pd.Series([bad], dtype=object)).iloc[0])


def test_date_time_problems_empty_for_clean_flights(flights):
    assert date_time_problems(flights).empty
    assert date_time_problems(to_bts_dates(flights)).empty


def test_date_time_problems_reports_each_bad_row(flights):
    broken = flights.copy()
    broken["CRS_DEP_TIME"] = broken["CRS_DEP_TIME"].astype(object)
    broken.loc[0, "FL_DATE"] = "2022/01/01"
    broken.loc[1, "CRS_DEP_TIME"] = 1275
    broken.loc[2, "CRS_DEP_TIME"] = "abc"
    problems = date_time_problems(broken)
    assert problems.index.tolist() == [0, 1, 2]
    assert "FL_DATE not YYYY-MM-DD" in problems.loc[0, "PROBLEM"]
    assert problems.loc[1, "PROBLEM"] == "CRS_DEP_TIME minutes >= 60"
    assert problems.loc[2, "PROBLEM"] == "CRS_DEP_TIME missing or not a number"


def test_date_time_problems_checks_arrival_time_when_present(flights):
    broken = flights.assign(CRS_ARR_TIME=[1200, 2500, 1300])
    problems = date_time_problems(broken)
    assert problems.index.tolist() == [1]
    assert problems.loc[1, "PROBLEM"] == "CRS_ARR_TIME outside 0-2400"


def test_date_format_counts(flights):
    mixed = pd.concat([flights, to_bts_dates(flights)])["FL_DATE"].tolist()
    counts = date_format_counts(mixed + ["not a date"])
    assert list(counts.values()) == [3, 3, 1]


def test_main_stops_and_lists_malformed_rows(flights, tmp_path, monkeypatch):
    broken = flights.copy()
    broken.loc[1, "CRS_DEP_TIME"] = 1275
    input_path = tmp_path / "flights_clean.parquet"
    output_path = tmp_path / "features.parquet"
    broken.to_parquet(input_path, index=False)
    monkeypatch.setattr(
        sys, "argv", ["build_features.py", str(input_path), str(output_path)]
    )

    with pytest.raises(SystemExit, match="Stopped"):
        build_features.main()

    assert not output_path.exists()
    problems = pd.read_csv(tmp_path / PROBLEMS_FILENAME)
    assert problems["row"].tolist() == [1]
