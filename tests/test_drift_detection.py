import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_detection import (
    _read_table,
    calculate_drift,
    jensen_shannon_divergence,
    kolmogorov_smirnov_test,
    population_stability_index,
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
