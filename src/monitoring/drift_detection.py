"""Statistical tests for detecting drift in incoming flight features.

The reference data should be the same 2022-2023 data used to train the model
(or a compact reference Parquet sample built from it). Incoming traffic can be
supplied as a DataFrame, CSV/Parquet file, JSONL file, or directory containing
``requests-*.jsonl`` files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from src.monitoring.request_logs import list_log_files, log_file_date, read_log_rows

DEFAULT_REFERENCE_PATH = Path("data/processed/flights_clean.parquet")
DEFAULT_CATEGORICAL_FEATURES = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
DEFAULT_NUMERICAL_FEATURES = ["DISTANCE", "CRS_DEP_TIME", "CRS_ARR_TIME"]
DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_PSI_TOP_K = 25
DEFAULT_JS_THRESHOLD = 0.1
DEFAULT_KS_P_VALUE_THRESHOLD = 0.05
DEFAULT_KS_STAT_THRESHOLD = 0.1
DEFAULT_REFERENCE_SAMPLE_SIZE = 10_000
DEFAULT_REFERENCE_RANDOM_STATE = 42
EPSILON = 1e-6
OTHER_CATEGORY = "OTHER"


def _validate_samples(
    reference: pd.Series, current: pd.Series
) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()
    if reference.empty or current.empty:
        raise ValueError("Both reference and current samples must contain values")
    return reference, current


def _filter_live_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep live traffic and legacy rows without a mode column; drop sandbox rows."""
    if "mode" not in df.columns or df.empty:
        return df
    mode = df["mode"].astype("string").str.strip().str.lower()
    return df[mode.isna() | (mode == "live")].reset_index(drop=True)


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    top_k: int = DEFAULT_PSI_TOP_K,
    epsilon: float = EPSILON,
) -> float:
    """Calculate PSI for a categorical feature.

    The top ``top_k`` categories are selected from the reference sample.
    Every other category in both samples is grouped into ``OTHER``. This
    reduces noise from many tiny bins while preserving a signal when a
    substantial amount of traffic moves to rare or new categories.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least one")
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero")
    reference, current = _validate_samples(reference, current)
    top_categories = reference.value_counts().head(top_k).index.tolist()
    reference = reference.where(reference.isin(top_categories), OTHER_CATEGORY)
    current = current.where(current.isin(top_categories), OTHER_CATEGORY)
    categories = [*top_categories]
    if OTHER_CATEGORY not in categories:
        categories.append(OTHER_CATEGORY)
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


def jensen_shannon_divergence(
    reference: pd.Series, current: pd.Series, *, epsilon: float = EPSILON
) -> float:
    """Calculate the bounded, symmetric JS divergence for a categorical feature."""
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
    reference_proportions = reference_proportions.to_numpy(dtype=float) + epsilon
    current_proportions = current_proportions.to_numpy(dtype=float) + epsilon
    reference_proportions /= reference_proportions.sum()
    current_proportions /= current_proportions.sum()
    return float(
        jensenshannon(reference_proportions, current_proportions, base=2.0) ** 2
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
    categorical_features: Sequence[str] = DEFAULT_CATEGORICAL_FEATURES,
    numerical_features: Sequence[str] = DEFAULT_NUMERICAL_FEATURES,
    psi_threshold: float = DEFAULT_PSI_THRESHOLD,
    psi_top_k: int = DEFAULT_PSI_TOP_K,
    js_threshold: float = DEFAULT_JS_THRESHOLD,
    ks_p_value_threshold: float = DEFAULT_KS_P_VALUE_THRESHOLD,
    ks_stat_threshold: float = DEFAULT_KS_STAT_THRESHOLD,
    live_only: bool = True,
) -> pd.DataFrame:
    """Calculate drift results per requested feature.

    Returns columns ``feature``, ``test``, ``statistic``, ``p_value``, and
    ``drifted``. PSI and JS results are drifted when their divergence is at
    least the configured threshold; KS results are drifted when both
    ``p_value < ks_p_value_threshold`` and ``statistic >= ks_stat_threshold``.
    When ``live_only`` is True and a ``mode`` column exists in ``current``,
    non-live (e.g., ``sandbox``) rows are excluded.
    """
    if (
        psi_threshold < 0
        or js_threshold < 0
        or ks_p_value_threshold < 0
        or ks_stat_threshold < 0
    ):
        raise ValueError("Drift thresholds must not be negative")
    if ks_p_value_threshold > 1:
        raise ValueError("ks_p_value_threshold must be at most one")
    if psi_top_k < 1:
        raise ValueError("psi_top_k must be at least one")

    current_data = _filter_live_rows(current) if live_only else current
    if reference.empty or current_data.empty:
        raise ValueError("Reference and current data must not be empty")

    results: list[dict[str, object]] = []
    for feature in categorical_features:
        if feature not in reference or feature not in current_data:
            raise ValueError(f"Feature {feature!r} is missing from one of the datasets")
        psi = population_stability_index(
            reference[feature], current_data[feature], top_k=psi_top_k
        )
        results.append(
            {
                "feature": feature,
                "test": "PSI",
                "statistic": psi,
                "p_value": np.nan,
                "drifted": bool(psi >= psi_threshold),
            }
        )
        js = jensen_shannon_divergence(reference[feature], current_data[feature])
        results.append(
            {
                "feature": feature,
                "test": "JS",
                "statistic": js,
                "p_value": np.nan,
                "drifted": bool(js >= js_threshold),
            }
        )

    for feature in numerical_features:
        if feature not in reference or feature not in current_data:
            raise ValueError(f"Feature {feature!r} is missing from one of the datasets")
        statistic, p_value = kolmogorov_smirnov_test(
            reference[feature], current_data[feature]
        )
        results.append(
            {
                "feature": feature,
                "test": "KS",
                "statistic": statistic,
                "p_value": p_value,
                "drifted": bool(
                    p_value < ks_p_value_threshold and statistic >= ks_stat_threshold
                ),
            }
        )
    return pd.DataFrame(
        results, columns=["feature", "test", "statistic", "p_value", "drifted"]
    )


def build_reference_sample(
    reference: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    sample_size: int = DEFAULT_REFERENCE_SAMPLE_SIZE,
    random_state: int = DEFAULT_REFERENCE_RANDOM_STATE,
) -> pd.DataFrame:
    """Slice monitored columns and take a deterministic sample for VM2 baselines."""
    if sample_size < 1:
        raise ValueError("sample_size must be at least one")
    if reference.empty:
        raise ValueError("Reference data must not be empty")

    selected = (
        list(columns)
        if columns is not None
        else [*DEFAULT_CATEGORICAL_FEATURES, *DEFAULT_NUMERICAL_FEATURES]
    )
    missing = [col for col in selected if col not in reference.columns]
    if missing:
        raise ValueError(f"Reference data is missing required columns: {missing}")

    subset = reference.loc[:, selected]
    if len(subset) > sample_size:
        subset = subset.sample(n=sample_size, random_state=random_state)
    return subset.reset_index(drop=True)


def save_reference_sample(
    reference: pd.DataFrame | str | Path,
    output_path: str | Path,
    *,
    columns: Sequence[str] | None = None,
    sample_size: int = DEFAULT_REFERENCE_SAMPLE_SIZE,
    random_state: int = DEFAULT_REFERENCE_RANDOM_STATE,
) -> Path:
    """Build and atomically save a compact reference Parquet sample."""
    source_df = (
        _read_table(reference) if isinstance(reference, (str, Path)) else reference
    )
    sample_df = build_reference_sample(
        source_df,
        columns=columns,
        sample_size=sample_size,
        random_state=random_state,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    sample_df.to_parquet(tmp, index=False)
    os.replace(tmp, target)
    return target


def write_drift_output(
    results: pd.DataFrame,
    output_path: str | Path,
    *,
    n_reference_rows: int | None = None,
    n_current_rows: int | None = None,
) -> Path:
    """Atomically write drift results to CSV (default) or strict JSON (.json)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")

    if target.suffix.lower() == ".json":

        def _safe_float(value: Any) -> float | None:
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return None
            return float(value)

        records = [
            {
                "feature": str(row["feature"]),
                "test": str(row["test"]),
                "statistic": _safe_float(row["statistic"]),
                "p_value": _safe_float(row["p_value"]),
                "drifted": bool(row["drifted"]),
            }
            for row in results.to_dict(orient="records")
        ]
        n_drifted = sum(1 for item in records if item["drifted"])
        payload = {
            "evaluated_at": datetime.now(UTC).isoformat(),
            "n_reference_rows": n_reference_rows,
            "n_current_rows": n_current_rows,
            "n_drifted": n_drifted,
            "any_drifted": n_drifted > 0,
            "results": records,
        }
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    else:
        results.to_csv(tmp, index=False)

    os.replace(tmp, target)
    return target


def _read_jsonl_file(path: Path, **kwargs) -> pd.DataFrame:
    """Stream one JSON-lines file (plain or .gz) without type or date conversion."""
    return read_log_rows([path], **{"live_only": False, **kwargs})


def _within_window(path: Path, window_days: int, today: date) -> bool:
    file_date = log_file_date(path)
    return file_date is not None and file_date > today - timedelta(days=window_days)


def _read_table(
    path: str | Path,
    *,
    window_days: int | None = None,
    today: date | None = None,
    live_only: bool = False,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read a table file or a directory of requests-*.jsonl[.gz] logs.

    For a directory, ``window_days`` keeps only the logs of the last N UTC days
    (today included), so drift reflects recent traffic instead of all history.
    JSON lines are streamed: ``live_only`` drops sandbox rows and ``columns``
    keeps only those fields before anything reaches pandas, so a week of
    (mostly sandbox) logs never sits in memory whole.
    """
    if window_days is not None and window_days < 1:
        raise ValueError("window_days must be at least one")
    table_path = Path(path)
    if table_path.is_dir():
        jsonl_files = list_log_files(table_path)
        if window_days is not None:
            today = today or datetime.now(UTC).date()
            jsonl_files = [
                f for f in jsonl_files if _within_window(f, window_days, today)
            ]
        if not jsonl_files:
            raise ValueError(
                f"No requests-*.jsonl files found in directory {table_path}"
                + (f" for the last {window_days} days" if window_days else "")
            )
        return read_log_rows(jsonl_files, live_only=live_only, columns=columns)

    suffix = table_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(table_path)
    if suffix == ".csv":
        return pd.read_csv(table_path)
    if suffix == ".jsonl" or table_path.name.endswith(".jsonl.gz"):
        return _read_jsonl_file(table_path, live_only=live_only, columns=columns)
    raise ValueError(
        f"Unsupported input format {table_path.suffix!r}; use CSV, Parquet, or JSONL"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--current", type=Path)
    parser.add_argument(
        "--categorical", nargs="*", default=DEFAULT_CATEGORICAL_FEATURES
    )
    parser.add_argument("--numerical", nargs="*", default=DEFAULT_NUMERICAL_FEATURES)
    parser.add_argument("--psi-threshold", type=float, default=DEFAULT_PSI_THRESHOLD)
    parser.add_argument("--psi-top-k", type=int, default=DEFAULT_PSI_TOP_K)
    parser.add_argument("--js-threshold", type=float, default=DEFAULT_JS_THRESHOLD)
    parser.add_argument(
        "--ks-p-value-threshold",
        type=float,
        default=DEFAULT_KS_P_VALUE_THRESHOLD,
    )
    parser.add_argument(
        "--ks-stat-threshold",
        type=float,
        default=DEFAULT_KS_STAT_THRESHOLD,
    )
    parser.add_argument(
        "--include-sandbox",
        action="store_true",
        help="Include non-live (e.g. sandbox) rows instead of filtering to mode='live'",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        help="With a --current directory, only read request logs of the last N UTC days",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write drift results atomically as CSV (default) or JSON (.json)",
    )
    parser.add_argument(
        "--save-reference-sample",
        type=Path,
        help="Build and save a compact reference Parquet sample from --reference",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_REFERENCE_SAMPLE_SIZE,
        help="Maximum rows for --save-reference-sample",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_REFERENCE_RANDOM_STATE,
        help="Random seed for --save-reference-sample",
    )
    args = parser.parse_args(argv)

    if args.current is None and args.save_reference_sample is None:
        parser.error("Provide --current and/or --save-reference-sample")

    reference_df = _read_table(args.reference)

    if args.save_reference_sample is not None:
        save_reference_sample(
            reference_df,
            args.save_reference_sample,
            columns=[*args.categorical, *args.numerical],
            sample_size=args.sample_size,
            random_state=args.random_state,
        )

    if args.current is None:
        return

    current_df = _read_table(
        args.current,
        window_days=args.window_days,
        live_only=not args.include_sandbox,
        # only what calculate_drift reads, so the other fields never load
        columns=[*args.categorical, *args.numerical, "mode"],
    )
    effective_current = (
        current_df if args.include_sandbox else _filter_live_rows(current_df)
    )
    results = calculate_drift(
        reference_df,
        effective_current,
        categorical_features=args.categorical,
        numerical_features=args.numerical,
        psi_threshold=args.psi_threshold,
        psi_top_k=args.psi_top_k,
        js_threshold=args.js_threshold,
        ks_p_value_threshold=args.ks_p_value_threshold,
        ks_stat_threshold=args.ks_stat_threshold,
        live_only=False,
    )
    if args.output:
        write_drift_output(
            results,
            args.output,
            n_reference_rows=len(reference_df),
            n_current_rows=len(effective_current),
        )
    else:
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
