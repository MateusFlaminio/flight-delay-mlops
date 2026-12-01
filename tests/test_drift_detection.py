import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_detection import (
    DEFAULT_CATEGORICAL_FEATURES,
    DEFAULT_NUMERICAL_FEATURES,
    _read_table,
    build_reference_sample,
    calculate_drift,
    jensen_shannon_divergence,
    kolmogorov_smirnov_test,
    main,
    population_stability_index,
    save_reference_sample,
)


def test_read_table_reads_jsonl_without_type_or_date_conversion(tmp_path) -> None:
    jsonl_path = tmp_path / "requests-1.jsonl"
    jsonl_path.write_text(
        '{"flight_id":"00123","timestamp":"2024-01-02T03:04:05"}\n',
        encoding="utf-8",
    )

    result = _read_table(jsonl_path)

    assert result.to_dict("records") == [
        {"flight_id": "00123", "timestamp": "2024-01-02T03:04:05"}
    ]


def test_read_table_reads_matching_jsonl_files_from_directory(tmp_path) -> None:
    (tmp_path / "requests-2.jsonl").write_text('{"flight_id":"2"}\n', encoding="utf-8")
    (tmp_path / "requests-1.jsonl").write_text('{"flight_id":"1"}\n', encoding="utf-8")
    (tmp_path / "other.jsonl").write_text('{"flight_id":"ignored"}\n', encoding="utf-8")

    result = _read_table(tmp_path)

    assert result.to_dict("records") == [{"flight_id": "1"}, {"flight_id": "2"}]


def test_read_table_accepts_str_path_skips_empty_jsonl_and_keeps_hhmm_ints(
    tmp_path,
) -> None:
    (tmp_path / "requests-2024-01-14.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "requests-2024-01-15.jsonl").write_text(
        '{"CRS_DEP_TIME":900,"CRS_ARR_TIME":1145,"mode":"live"}\n',
        encoding="utf-8",
    )

    result = _read_table(str(tmp_path))

    assert len(result) == 1
    assert pd.api.types.is_integer_dtype(result["CRS_DEP_TIME"])
    assert pd.api.types.is_integer_dtype(result["CRS_ARR_TIME"])
    assert result["CRS_DEP_TIME"].tolist() == [900]


def test_population_stability_index_is_zero_for_identical_categories() -> None:
    sample = pd.Series(["AA", "DL", "AA", "UA"])

    assert population_stability_index(sample, sample) == pytest.approx(0.0)


def test_population_stability_index_flags_new_category() -> None:
    reference = pd.Series(["AA"] * 90 + ["DL"] * 10)
    current = pd.Series(["UA"] * 90 + ["DL"] * 10)

    assert population_stability_index(reference, current) > 0.2


def test_population_stability_index_groups_rare_categories() -> None:
    reference = pd.Series(["AA"] * 95 + [f"RARE_{i}" for i in range(5)])
    current = pd.Series(["AA"] * 95 + [f"NEW_{i}" for i in range(5)])

    assert population_stability_index(reference, current, top_k=1) == pytest.approx(0.0)


def test_population_stability_index_detects_mass_shift_to_other() -> None:
    reference = pd.Series(["AA"] * 90 + [f"RARE_{i}" for i in range(10)])
    current = pd.Series(["AA"] * 50 + [f"NEW_{i}" for i in range(50)])

    assert population_stability_index(reference, current, top_k=1) > 0.2


def test_population_stability_index_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        population_stability_index(pd.Series(["AA"]), pd.Series(["AA"]), top_k=0)


def test_jensen_shannon_divergence_is_zero_for_identical_categories() -> None:
    sample = pd.Series(["AA", "DL", "AA", "UA"])

    assert jensen_shannon_divergence(sample, sample) == pytest.approx(0.0)


def test_jensen_shannon_divergence_is_symmetric_and_bounded() -> None:
    reference = pd.Series(["AA"] * 90 + ["DL"] * 10)
    current = pd.Series(["UA"] * 90 + ["DL"] * 10)

    forward = jensen_shannon_divergence(reference, current)
    reverse = jensen_shannon_divergence(current, reference)

    assert forward == pytest.approx(reverse)
    assert 0.0 <= forward <= 1.0


def test_ks_test_detects_numeric_shift() -> None:
    reference = pd.Series(np.arange(100))
    current = pd.Series(np.arange(100) + 1000)

    statistic, p_value = kolmogorov_smirnov_test(reference, current)

    assert statistic > 0.9
    assert p_value < 0.05


def test_calculate_drift_returns_psi_and_ks_results() -> None:
    reference = pd.DataFrame(
        {"carrier": ["AA", "DL", "AA", "DL"], "distance": [100, 110, 120, 130]}
    )
    current = pd.DataFrame(
        {"carrier": ["UA", "UA", "UA", "AA"], "distance": [1000, 1010, 1020, 1030]}
    )

    result = calculate_drift(
        reference,
        current,
        categorical_features=["carrier"],
        numerical_features=["distance"],
    )

    assert list(result["test"]) == ["PSI", "JS", "KS"]
    assert result.set_index("test")["drifted"].to_dict() == {
        "PSI": True,
        "JS": True,
        "KS": True,
    }


@pytest.mark.parametrize(
    "reference,current",
    [(pd.Series(dtype="object"), pd.Series(["AA"])), (pd.Series(["AA"]), pd.Series())],
)
def test_statistics_reject_empty_samples(
    reference: pd.Series, current: pd.Series
) -> None:
    with pytest.raises(ValueError, match="must contain values"):
        population_stability_index(reference, current)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"psi_threshold": -0.1},
        {"js_threshold": -0.1},
        {"ks_p_value_threshold": -0.05},
        {"ks_p_value_threshold": 1.1},
        {"ks_stat_threshold": -0.01},
    ],
)
def test_calculate_drift_rejects_invalid_thresholds(kwargs: dict[str, float]) -> None:
    frame = pd.DataFrame({"carrier": ["AA", "DL"], "distance": [100.0, 200.0]})
    with pytest.raises(ValueError):
        calculate_drift(
            frame,
            frame,
            categorical_features=["carrier"],
            numerical_features=["distance"],
            **kwargs,
        )


def test_ks_stat_threshold_gates_tiny_shift_at_large_sample_size() -> None:
    rng = np.random.default_rng(7)
    n = 20_000
    base = rng.normal(1200.0, 300.0, size=n)
    reference = pd.DataFrame({"distance": base})
    current = pd.DataFrame({"distance": base + 20.0})

    gated = calculate_drift(
        reference,
        current,
        categorical_features=[],
        numerical_features=["distance"],
        ks_p_value_threshold=0.05,
        ks_stat_threshold=0.1,
    ).iloc[0]

    assert gated["p_value"] < 0.05
    assert gated["statistic"] < 0.1
    assert bool(gated["drifted"]) is False

    ungated = calculate_drift(
        reference,
        current,
        categorical_features=[],
        numerical_features=["distance"],
        ks_p_value_threshold=0.05,
        ks_stat_threshold=0.0,
    ).iloc[0]
    assert bool(ungated["drifted"]) is True


def test_calculate_drift_excludes_sandbox_rows_by_default() -> None:
    reference = pd.DataFrame(
        {"carrier": ["AA", "DL"] * 50, "distance": [500.0, 600.0] * 50}
    )
    live = reference.assign(mode="live")
    sandbox = pd.DataFrame(
        {
            "carrier": ["NK"] * 100,
            "distance": [3000.0] * 100,
            "mode": ["sandbox"] * 100,
        }
    )
    mixed = pd.concat([live, sandbox], ignore_index=True)

    live_result = calculate_drift(
        reference,
        mixed,
        categorical_features=["carrier"],
        numerical_features=["distance"],
    )
    assert not live_result["drifted"].any()

    all_result = calculate_drift(
        reference,
        mixed,
        categorical_features=["carrier"],
        numerical_features=["distance"],
        live_only=False,
    )
    assert all_result["drifted"].all()


def test_calculate_drift_keeps_legacy_rows_without_mode_and_rejects_all_sandbox() -> (
    None
):
    reference = pd.DataFrame({"carrier": ["AA", "DL"], "distance": [500.0, 600.0]})
    legacy_result = calculate_drift(
        reference,
        reference.copy(),
        categorical_features=["carrier"],
        numerical_features=["distance"],
    )
    assert not legacy_result["drifted"].any()

    only_sandbox = reference.assign(mode="sandbox")
    with pytest.raises(ValueError, match="must not be empty"):
        calculate_drift(
            reference,
            only_sandbox,
            categorical_features=["carrier"],
            numerical_features=["distance"],
        )


def test_build_and_save_reference_sample_is_deterministic_and_atomic(tmp_path) -> None:
    rng = np.random.default_rng(1)
    n = 200
    full = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "UA"], size=n),
            "ORIGIN": rng.choice(["JFK", "LAX", "ORD"], size=n),
            "DEST": rng.choice(["LAX", "JFK", "ATL"], size=n),
            "DISTANCE": rng.normal(1200.0, 200.0, size=n),
            "CRS_DEP_TIME": rng.integers(600, 2000, size=n),
            "CRS_ARR_TIME": rng.integers(800, 2300, size=n),
            "EXTRA_COLUMN": "drop_me",
        }
    )

    s1 = build_reference_sample(full, sample_size=50, random_state=42)
    s2 = build_reference_sample(full, sample_size=50, random_state=42)

    expected_cols = [*DEFAULT_CATEGORICAL_FEATURES, *DEFAULT_NUMERICAL_FEATURES]
    assert list(s1.columns) == expected_cols
    assert len(s1) == 50
    pd.testing.assert_frame_equal(s1, s2)

    out_path = tmp_path / "artifacts" / "reference_sample.parquet"
    saved = save_reference_sample(full, out_path, sample_size=50, random_state=42)
    assert saved == out_path
    assert out_path.exists()
    assert not out_path.with_name(f"{out_path.name}.tmp").exists()

    reloaded = _read_table(out_path)
    assert list(reloaded.columns) == expected_cols
    assert len(reloaded) == 50


def test_cli_wires_ks_stat_threshold_filters_sandbox_and_writes_json_and_csv(
    tmp_path,
) -> None:
    rng = np.random.default_rng(7)
    n = 2_000
    base = rng.normal(1200.0, 300.0, size=n)
    reference = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": ["AA"] * n,
            "ORIGIN": ["JFK"] * n,
            "DEST": ["LAX"] * n,
            "DISTANCE": base,
            "CRS_DEP_TIME": [900] * n,
            "CRS_ARR_TIME": [1200] * n,
        }
    )
    ref_csv = tmp_path / "ref.csv"
    reference.to_csv(ref_csv, index=False)

    # 1) Build compact reference sample without passing --current
    compact_ref = tmp_path / "reference_sample.parquet"
    main(
        [
            "--reference",
            str(ref_csv),
            "--save-reference-sample",
            str(compact_ref),
            "--sample-size",
            "1000",
        ]
    )
    assert compact_ref.exists()

    # 2) Write live (moderate shift: KS ~ 0.13) + heavily drifted sandbox into log dir
    log_dir = tmp_path / "request_logs"
    log_dir.mkdir()
    live = reference.copy()
    live["DISTANCE"] = base + 100.0
    live["mode"] = "live"
    sandbox = reference.head(500).copy()
    sandbox["OP_UNIQUE_CARRIER"] = "NK"
    sandbox["mode"] = "sandbox"
    pd.concat([live, sandbox], ignore_index=True).to_json(
        log_dir / "requests-2024-01-15.jsonl", orient="records", lines=True
    )

    # High --ks-stat-threshold should suppress DISTANCE drift; sandbox carrier excluded
    out_json = tmp_path / "drift.json"
    main(
        [
            "--reference",
            str(ref_csv),
            "--current",
            str(log_dir),
            "--ks-stat-threshold",
            "0.5",
            "--output",
            str(out_json),
        ]
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_current_rows"] == n
    assert payload["any_drifted"] is False
    assert not out_json.with_name(f"{out_json.name}.tmp").exists()
    psi_entry = next(r for r in payload["results"] if r["test"] == "PSI")
    assert psi_entry["p_value"] is None

    # Low --ks-stat-threshold should flag DISTANCE drift and write atomic CSV
    out_csv = tmp_path / "drift.csv"
    main(
        [
            "--reference",
            str(ref_csv),
            "--current",
            str(log_dir),
            "--ks-stat-threshold",
            "0.05",
            "--output",
            str(out_csv),
        ]
    )
    csv_df = pd.read_csv(out_csv)
    assert not out_csv.with_name(f"{out_csv.name}.tmp").exists()
    dist_row = csv_df.set_index(["feature", "test"]).loc[("DISTANCE", "KS")]
    assert bool(dist_row["drifted"]) is True


def test_read_table_window_days_keeps_only_recent_logs(tmp_path) -> None:
    from datetime import date

    for day in ("2026-11-20", "2026-11-24", "2026-11-30"):
        (tmp_path / f"requests-{day}.jsonl").write_text(
            json.dumps({"day": day}) + "\n", encoding="utf-8"
        )
    (tmp_path / "requests-1.jsonl").write_text('{"day":"bad"}\n', encoding="utf-8")

    result = _read_table(tmp_path, window_days=7, today=date(2026, 11, 30))
    assert result["day"].tolist() == ["2026-11-24", "2026-11-30"]

    everything = _read_table(tmp_path)
    assert len(everything) == 4

    with pytest.raises(ValueError, match="last 1 days"):
        _read_table(tmp_path, window_days=1, today=date(2026, 12, 5))
    with pytest.raises(ValueError, match="window_days"):
        _read_table(tmp_path, window_days=0)
