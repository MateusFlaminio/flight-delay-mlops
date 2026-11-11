import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_detection import (
    calculate_drift,
    kolmogorov_smirnov_test,
    population_stability_index,
)


def test_population_stability_index_is_zero_for_identical_categories() -> None:
    sample = pd.Series(["AA", "DL", "AA", "UA"])

    assert population_stability_index(sample, sample) == pytest.approx(0.0)


def test_population_stability_index_flags_new_category() -> None:
    reference = pd.Series(["AA"] * 90 + ["DL"] * 10)
    current = pd.Series(["UA"] * 90 + ["DL"] * 10)

    assert population_stability_index(reference, current) > 0.2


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

    assert list(result["test"]) == ["PSI", "KS"]
    assert result.set_index("feature")["drifted"].to_dict() == {
        "carrier": True,
        "distance": True,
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
