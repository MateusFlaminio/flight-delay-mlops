"""Chronological train / validation / test splits by calendar month.

The evaluation sends flights from periods AFTER training data: validation
sould be after training process, NEVER SHUFFLED.

Split the clean flights (flights_clean.parquet), not features.parquet: FlightFeatures
must be fit on the training part only, so put it inside the Pipeline

    from sklearn.model_selection import cross_val_score
    from src.data.split import MonthlySplit, holdout_split

    train, test = holdout_split(flights, test_months=1)  # last month = final test
    cv = MonthlySplit(n_splits=3)                         # expanding window on train
    cross_val_score(pipeline, train, train[TARGET_COLUMN], cv=cv, scoring="f1_macro")

run: uv run python src/data/split.py
(month of each split is printed for ref)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # so `python src/data/split.py` works from any folder
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import parse_flight_dates

DEFAULT_INPUT_PATH = ROOT / "data/processed/flights_clean.parquet"

DATE_COLUMN = "FL_DATE"


def month_index(flights, date_column=DATE_COLUMN):
    """
    Calendar month of every flight as one integer (year * 12 + month - 1),
    so months compare and sort correctly across years.
    """
    dates = parse_flight_dates(flights[date_column])  # ISO or raw BTS, invalid -> error
    return (dates.dt.year * 12 + dates.dt.month - 1).to_numpy()


def month_label(index):
    """month_index value -> 'YYYY-MM'."""
    return f"{index // 12}-{index % 12 + 1:02d}"


def holdout_split(flights, test_months=1, date_column=DATE_COLUMN):
    """
    Last test_months for testing, everything before -> train
    Row order inside each part is kept
    """
    months = month_index(flights, date_column)
    unique = np.unique(months)
    if not 1 <= test_months < len(unique):
        raise ValueError(
            f"test_months must be between 1 and {len(unique) - 1} "
            f"(data has {len(unique)} months), got {test_months}"
        )
    is_test = months >= unique[-test_months]
    return flights[~is_test], flights[is_test]


def recent_holdout_split(
    flights,
    test_months=1,
    min_test_rows=0,
    min_train_months=2,
    date_column=DATE_COLUMN,
):
    """
    Like holdout_split, but the test window grows back one month at a time
    until it holds at least `min_test_rows` flights. The newest months can be
    live months with only a few labelled flights, and a quality gate on a few
    hundred rows is mostly noise.

    It never grows past `min_train_months` training months (the delay history
    needs earlier months); if the minimum can't be reached it stops there.
    Returns (train, test, n_test_months).
    """
    months = month_index(flights, date_column)
    unique = np.unique(months)
    if not 1 <= test_months < len(unique):
        raise ValueError(
            f"test_months must be between 1 and {len(unique) - 1} "
            f"(data has {len(unique)} months), got {test_months}"
        )
    rows_per_month = pd.Series(months).value_counts().reindex(unique).to_numpy()
    n_test = test_months
    while (
        rows_per_month[-n_test:].sum() < min_test_rows
        and len(unique) - (n_test + 1) >= min_train_months
    ):
        n_test += 1
    is_test = months >= unique[-n_test]
    return flights[~is_test], flights[is_test], n_test


class MonthlySplit:
    """
    Expanding-window cross-validation by calendar month
    Last `n_splits * val_months` months are used as validation, in order
    Each fold trains on every month before its validation months:
    Ex:
        6 months, n_splits=3:  train Jan-Feb | val Mar
                               train Jan-Mar | val Apr
                               train Jan-Apr | val May

    Yields positional indices, like sklearn splitter do
    """

    def __init__(self, n_splits=3, val_months=1, date_column=DATE_COLUMN):
        if n_splits < 1 or val_months < 1:
            raise ValueError("n_splits and val_months must be >= 1")
        self.n_splits = n_splits
        self.val_months = val_months
        self.date_column = date_column

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        months = month_index(X, self.date_column)
        unique = np.unique(months)
        needed = self.n_splits * self.val_months + 1  # at least 1 training month
        if len(unique) < needed:
            raise ValueError(
                f"{self.n_splits} splits x {self.val_months} validation month(s) "
                f"need at least {needed} months, data has {len(unique)}"
            )

        positions = np.arange(len(months))
        for fold in range(self.n_splits):
            start = len(unique) - (self.n_splits - fold) * self.val_months
            val_months = unique[start : start + self.val_months]
            train = positions[months < val_months[0]]
            val = positions[np.isin(months, val_months)]
            yield train, val


def describe(flights, n_splits=3, val_months=1, test_months=1):
    """Text summary of the hold-out and the CV folds (months and row counts)."""

    def span(months):
        unique = np.unique(months)
        return f"{month_label(unique[0])}..{month_label(unique[-1])}"

    train, test = holdout_split(flights, test_months)
    train_months = month_index(train)
    lines = [
        (
            f"holdout: train {span(train_months)} ({len(train):,} rows) | "
            f"test {span(month_index(test))} ({len(test):,} rows)"
        )
    ]
    cv = MonthlySplit(n_splits, val_months)
    for fold, (tr, va) in enumerate(cv.split(train), start=1):
        lines.append(
            f"fold {fold}: train {span(train_months[tr])} ({len(tr):,}) | "
            f"val {span(train_months[va])} ({len(va):,})"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Show the chronological splits.")
    parser.add_argument("input_path", nargs="?", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--val-months", type=int, default=1)
    parser.add_argument("--test-months", type=int, default=1)
    args = parser.parse_args()

    flights = pd.read_parquet(args.input_path, columns=[DATE_COLUMN])
    print(describe(flights, args.n_splits, args.val_months, args.test_months))


if __name__ == "__main__":
    sys.exit(main())
