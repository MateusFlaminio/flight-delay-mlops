"""Statistical tests for detecting drift in incoming flight features.

The reference data should be the same 2022-2023 data used to train the model.
Incoming traffic can be supplied as a DataFrame or as a CSV/Parquet file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_REFERENCE_PATH = Path("data/processed/flights_clean.parquet")
DEFAULT_CATEGORICAL_FEATURES = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
DEFAULT_NUMERICAL_FEATURES = ["DISTANCE", "CRS_DEP_TIME", "CRS_ARR_TIME"]
DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_KS_P_VALUE_THRESHOLD = 0.05
EPSILON = 1e-6


def _validate_samples(
    reference: pd.Series, current: pd.Series
) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()
    if reference.empty or current.empty:
        raise ValueError("Both reference and current samples must contain values")
    return reference, current


def population_stability_index(
    reference: pd.Series, current: pd.Series, *, epsilon: float = EPSILON
) -> float:
    """Calculate PSI for a categorical feature.

    PSI is calculated over the union of categories, with a small additive
    correction so categories absent from one sample remain measurable.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero")
    reference, current = _validate_samples(reference, current)
    categories = sorted(set(reference) | set(current), key=str)
    reference_proportions = reference.value_counts(normalize=True).reindex(
        categories, fill_value=0.0
    )
    current_proportions = current.value_counts(normalize=True).reindex(
        categories, fill_value=0.0
    )
    reference_proportions = reference_proportions.clip(lower=epsilon)
    current_proportions = current_proportions.clip(lower=epsilon)
    return float(
        (
            (current_proportions - reference_proportions)
            * np.log(current_proportions / reference_proportions)
        ).sum()
    )


def kolmogorov_smirnov_test(
    reference: pd.Series, current: pd.Series
) -> tuple[float, float]:
    """Return the two-sample KS statistic and p-value for a numeric feature."""
    reference, current = _validate_samples(reference, current)
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()
    if reference.empty or current.empty:
        raise ValueError("Both samples must contain numeric values")
    result = ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


def calculate_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    categorical_features: list[str] | tuple[str, ...] = DEFAULT_CATEGORICAL_FEATURES,
    numerical_features: list[str] | tuple[str, ...] = DEFAULT_NUMERICAL_FEATURES,
    psi_threshold: float = DEFAULT_PSI_THRESHOLD,
    ks_p_value_threshold: float = DEFAULT_KS_P_VALUE_THRESHOLD,
) -> pd.DataFrame:
    """Calculate one drift result per requested feature.

    Returns columns ``feature``, ``test``, ``statistic``, ``p_value`` and
    ``drifted``. A PSI result is drifted when PSI is at least
    ``psi_threshold``; a KS result is drifted when its p-value is below
    ``ks_p_value_threshold``.
    """
    if psi_threshold < 0 or ks_p_value_threshold < 0:
        raise ValueError("Drift thresholds must not be negative")
    if reference.empty or current.empty:
        raise ValueError("Reference and current data must not be empty")

    results: list[dict[str, object]] = []
    for feature in categorical_features:
        if feature not in reference or feature not in current:
            raise ValueError(f"Feature {feature!r} is missing from one of the datasets")
        psi = population_stability_index(reference[feature], current[feature])
        results.append(
            {
                "feature": feature,
                "test": "PSI",
                "statistic": psi,
                "p_value": np.nan,
                "drifted": psi >= psi_threshold,
            }
        )

    for feature in numerical_features:
        if feature not in reference or feature not in current:
            raise ValueError(f"Feature {feature!r} is missing from one of the datasets")
        statistic, p_value = kolmogorov_smirnov_test(
            reference[feature], current[feature]
        )
        results.append(
            {
                "feature": feature,
                "test": "KS",
                "statistic": statistic,
                "p_value": p_value,
                "drifted": p_value < ks_p_value_threshold,
            }
        )
    return pd.DataFrame(
        results, columns=["feature", "test", "statistic", "p_value", "drifted"]
    )


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format {path.suffix!r}; use CSV or Parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument(
        "--categorical", nargs="*", default=DEFAULT_CATEGORICAL_FEATURES
    )
    parser.add_argument("--numerical", nargs="*", default=DEFAULT_NUMERICAL_FEATURES)
    parser.add_argument("--psi-threshold", type=float, default=DEFAULT_PSI_THRESHOLD)
    parser.add_argument(
        "--ks-p-value-threshold",
        type=float,
        default=DEFAULT_KS_P_VALUE_THRESHOLD,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results = calculate_drift(
        _read_table(args.reference),
        _read_table(args.current),
        categorical_features=args.categorical,
        numerical_features=args.numerical,
        psi_threshold=args.psi_threshold,
        ks_p_value_threshold=args.ks_p_value_threshold,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)
    else:
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
