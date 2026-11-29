"""Quick profiling of the cleaned flights dataset.

Prints shape, date coverage, delay statistics, class balance, and the
carriers/origins/months that account for the most delays.

With --detail it also lists every column stored in the parquet file (including
the ones the summary does not load) with its data type, nulls, distinct values,
interval (min -> max) and, for low-cardinality columns, the most common values.

Usage:
    python scripts/inspect_data.py
    python scripts/inspect_data.py --detail
    python scripts/inspect_data.py --path data/processed/flights_clean.parquet --top 5
"""

import argparse
import textwrap
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DEFAULT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "flights_clean.parquet"
)

TARGET_COLUMN = "ARR_DELAY_CLASS"
CLASS_LABELS = {0: "EARLY", 1: "ON_TIME", 2: "MODERATE", 3: "SEVERE"}
CLASS_CODES = {label: code for code, label in CLASS_LABELS.items()}

# Only the columns needed for the summary, to keep memory use down.
COLUMNS = [
    "FL_DATE",
    "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "DISTANCE",
    "DEP_DELAY",
    "ARR_DELAY",
    TARGET_COLUMN,
]

DELAYED_THRESHOLD = 15  # minutes; the usual "late" definition
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Columns with at most this many distinct values get a top-values breakdown.
TOP_VALUE_LIMIT = 50
DETAIL_WIDTH = 96


def section(title, width=72):
    print(f"\n{'=' * width}\n{title}\n{'=' * width}")


def pct(series):
    return f"{series.mean() * 100:.1f}%"


def load(path):
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    return pd.read_parquet(path, columns=COLUMNS)


def read_column(path, name):
    """Read a single column so the detail pass never holds the whole frame."""
    return pq.read_table(path, columns=[name])[name].to_pandas()


def fmt_number(value):
    if pd.isna(value):
        return "n/a"
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def fmt_value(value):
    if pd.isna(value):
        return "n/a"
    if isinstance(value, pd.Timestamp):
        return f"{value:%Y-%m-%d}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return fmt_number(value)
    return str(value)


def column_kind(values):
    if pd.api.types.is_datetime64_any_dtype(values):
        return "datetime"
    if pd.api.types.is_numeric_dtype(values):
        return "integer" if pd.api.types.is_integer_dtype(values) else "float"
    return "categorical"


def value_interval(values, distinct):
    """Return the short interval for the inventory and the longer description."""
    if pd.api.types.is_datetime64_any_dtype(values):
        lo, hi = values.min(), values.max()
        short = f"{lo:%Y-%m-%d} -> {hi:%Y-%m-%d}"
        long = f"{short}  (span {(hi - lo).days:,} days, {distinct:,} distinct dates)"
        return short, long
    if pd.api.types.is_numeric_dtype(values):
        lo, hi = values.min(), values.max()
        short = f"{fmt_number(lo)} -> {fmt_number(hi)}"
        return short, f"{short}  (span {fmt_number(hi - lo)})"
    return (
        f"{distinct:,} distinct",
        "n/a (categorical; most common values listed below)",
    )


def value_counts_text(values, top=5):
    counts = values.value_counts(dropna=True).head(top)
    non_null = int(values.notna().sum())
    if non_null == 0:
        return "all values are null"
    return " | ".join(
        f"{fmt_value(value)}: {count / non_null * 100:.1f}%"
        for value, count in counts.items()
    )


def numeric_stats_text(values):
    quantiles = values.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    return (
        f"mean {fmt_number(values.mean())} | median {fmt_number(quantiles[0.5])} | "
        f"p1 {fmt_number(quantiles[0.01])} | p25 {fmt_number(quantiles[0.25])} | "
        f"p75 {fmt_number(quantiles[0.75])} | p99 {fmt_number(quantiles[0.99])}"
    )


def detail_line(label, text):
    prefix = f"    {label:<11}"
    print(
        textwrap.fill(
            str(text),
            width=DETAIL_WIDTH,
            initial_indent=prefix,
            subsequent_indent=" " * len(prefix),
        )
    )


def profile_column(path, name):
    values = read_column(path, name)
    total = len(values)
    nulls = int(values.isna().sum())
    distinct = int(values.nunique(dropna=True))
    kind = column_kind(values)
    short_interval, long_interval = value_interval(values, distinct)

    stats = None
    top = None
    if kind in {"integer", "float"}:
        stats = numeric_stats_text(values)
    if kind == "categorical" or distinct <= TOP_VALUE_LIMIT:
        top = value_counts_text(values)

    return {
        "name": name,
        "dtype": str(values.dtype),
        "kind": kind,
        "total": total,
        "nulls": nulls,
        "distinct": distinct,
        "short_interval": short_interval,
        "long_interval": long_interval,
        "stats": stats,
        "top": top,
    }


def column_detail(path):
    schema = pq.ParquetFile(path).schema_arrow
    rows = pq.ParquetFile(path).metadata.num_rows
    section(
        f"COLUMN DETAIL - {path.name}: {len(schema.names)} columns, {rows:,} rows",
        DETAIL_WIDTH,
    )

    profiles = [profile_column(path, name) for name in schema.names]

    print(f"{'#':>3}  {'column':<20}{'dtype':<16}{'nulls':>10}{'unique':>9}  interval")
    print("-" * DETAIL_WIDTH)
    for position, profile in enumerate(profiles, 1):
        print(
            f"{position:>3}  {profile['name']:<20}{profile['dtype']:<16}"
            f"{profile['nulls']:>10,}{profile['distinct']:>9,}"
            f"  {profile['short_interval']}"
        )

    print(f"\n{'=' * DETAIL_WIDTH}\nPER-COLUMN PROFILE\n{'=' * DETAIL_WIDTH}")
    for position, profile in enumerate(profiles, 1):
        print(f"\n{'-' * DETAIL_WIDTH}")
        print(
            f"{position:>3}. {profile['name']}  [{profile['dtype']}]  {profile['kind']}"
        )
        null_pct = profile["nulls"] / max(profile["total"], 1) * 100
        detail_line(
            "non-null",
            f"{profile['total'] - profile['nulls']:,} of {profile['total']:,}"
            f"  ({profile['nulls']:,} nulls, {null_pct:.1f}%)",
        )
        detail_line("unique", f"{profile['distinct']:,}")
        detail_line("interval", profile["long_interval"])
        if profile["stats"]:
            detail_line("stats", profile["stats"])
        if profile["top"]:
            detail_line("top", profile["top"])


def dataset_overview(df):
    section("DATASET OVERVIEW")
    dates = df["FL_DATE"]
    print(f"Rows:            {len(df):,}")
    print(f"Columns in summary: {len(df.columns)}")
    print(f"Date range:      {dates.min():%Y-%m-%d} -> {dates.max():%Y-%m-%d}")
    print(f"Days covered:    {dates.nunique():,}")
    print(f"Carriers:        {df['OP_UNIQUE_CARRIER'].nunique():,}")
    print(f"Origin airports: {df['ORIGIN'].nunique():,}")
    print(f"Destinations:    {df['DEST'].nunique():,}")
    print(f"Missing values:  {int(df.isna().sum().sum()):,}")


def delay_summary(df):
    section("DELAY SUMMARY (minutes)")
    arr = df["ARR_DELAY"]
    dep = df["DEP_DELAY"]
    delayed = arr >= DELAYED_THRESHOLD

    print(f"Mean arrival delay:   {arr.mean():+.1f}")
    print(f"Median arrival delay: {arr.median():+.1f}")
    print(f"90th percentile:      {arr.quantile(0.90):+.1f}")
    print(f"95th percentile:      {arr.quantile(0.95):+.1f}")
    print(f"Max arrival delay:    {arr.max():+.1f}")
    print(f"Mean departure delay: {dep.mean():+.1f}")
    print(f"Median departure delay: {dep.median():+.1f}")
    late_dep = dep >= DELAYED_THRESHOLD
    print(f"Departures >= 15 min late: {late_dep.sum():,} ({pct(late_dep)})")
    print(f"Departures early (< 0):    {(dep < 0).sum():,} ({pct(dep < 0)})")
    print(f"Flights >= 15 min late: {delayed.sum():,} ({pct(delayed)})")
    print(f"Flights > 60 min late:  {(arr > 60).sum():,} ({pct(arr > 60)})")
    print(f"Flights early (< 0):    {(arr < 0).sum():,} ({pct(arr < 0)})")


def class_balance(df):
    section("TARGET CLASS BALANCE")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    stats = df.groupby(TARGET_COLUMN)["ARR_DELAY"].agg(["count", "mean", "median"])

    print(f"{'class':<16}{'flights':>12}{'share':>8}{'avg delay':>11}{'median':>9}")
    for code, row in stats.iterrows():
        label = CLASS_LABELS.get(code, f"UNKNOWN({code})")
        share = row["count"] / len(df) * 100
        print(
            f"{label:<16}{int(row['count']):>12,}{share:>7.1f}%"
            f"{row['mean']:>+11.1f}{row['median']:>+9.1f}"
        )

    if len(counts) > 1:
        imbalance = counts.max() / counts.min()
        print(f"\nMajority/minority ratio: {imbalance:.1f}x")


def group_profile(df, keys, title, top, label):
    section(title)
    grouped = (
        df.groupby(keys, observed=True)
        .agg(
            flights=("ARR_DELAY", "size"),
            avg_dep_delay=("DEP_DELAY", "mean"),
            avg_arr_delay=("ARR_DELAY", "mean"),
            pct_delayed=("ARR_DELAY", lambda s: (s >= DELAYED_THRESHOLD).mean() * 100),
            pct_severe=(
                TARGET_COLUMN,
                lambda s: (s == CLASS_CODES["SEVERE"]).mean() * 100,
            ),
        )
        .sort_values("flights", ascending=False)
        .head(top)
    )
    grouped.index = [
        " -> ".join(str(part) for part in key) if isinstance(key, tuple) else str(key)
        for key in grouped.index
    ]
    grouped.index.name = label

    print(
        f"{label:<20}{'flights':>11}{'dep dly':>9}{'arr dly':>9}"
        f"{'% late':>8}{'% severe':>10}"
    )
    for name, row in grouped.iterrows():
        print(
            f"{name:<20}{int(row['flights']):>11,}{row['avg_dep_delay']:>+9.1f}"
            f"{row['avg_arr_delay']:>+9.1f}{row['pct_delayed']:>7.1f}%"
            f"{row['pct_severe']:>9.1f}%"
        )


def monthly_trend(df, top=5):
    section(f"WORST {top} MONTHS BY SHARE OF LATE FLIGHTS")
    monthly = (
        df.assign(MONTH=df["FL_DATE"].dt.to_period("M"))
        .groupby("MONTH", observed=True)
        .agg(
            flights=("ARR_DELAY", "size"),
            avg_arr_delay=("ARR_DELAY", "mean"),
            pct_delayed=("ARR_DELAY", lambda s: (s >= DELAYED_THRESHOLD).mean() * 100),
        )
        .sort_values("pct_delayed", ascending=False)
        .head(top)
    )
    print(f"{'month':<10}{'flights':>11}{'avg arr delay':>15}{'% late':>9}")
    for month, row in monthly.iterrows():
        print(
            f"{month!s:<10}{int(row['flights']):>11,}"
            f"{row['avg_arr_delay']:>+15.1f}{row['pct_delayed']:>8.1f}%"
        )


def day_of_week(df):
    section("AVERAGE ARRIVAL DELAY BY DAY OF WEEK")
    daily = (
        df.groupby("DAY_OF_WEEK", observed=True)["ARR_DELAY"]
        .agg(["size", "mean"])
        .sort_index()
    )
    for day, row in daily.iterrows():
        name = DAY_NAMES[day - 1] if 1 <= day <= 7 else str(day)
        print(f"{name:<10}{int(row['size']):>11,} flights{row['mean']:>+9.1f} min")


def distance_bands(df):
    section("DELAY BY FLIGHT DISTANCE")
    bands = pd.cut(
        df["DISTANCE"],
        bins=[0, 500, 1000, 1500, 3000, float("inf")],
        labels=["<500 mi", "500-1000", "1000-1500", "1500-3000", "3000+"],
    )
    stats = df.groupby(bands, observed=True)["ARR_DELAY"].agg(["size", "mean"])
    stats["pct_delayed"] = df.groupby(bands, observed=True)["ARR_DELAY"].apply(
        lambda s: (s >= DELAYED_THRESHOLD).mean() * 100
    )
    for band, row in stats.iterrows():
        print(
            f"{band!s:<12}{int(row['size']):>11,} flights"
            f"{row['mean']:>+9.1f} min avg{row['pct_delayed']:>8.1f}% late"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument(
        "--top", type=int, default=10, help="rows per ranking table (default: 10)"
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="also profile every column in the parquet (name, type, interval, values)",
    )
    args = parser.parse_args()

    if not args.path.exists():
        raise SystemExit(f"File not found: {args.path}")
    print(f"Reading {args.path} ...")
    if args.detail:
        column_detail(args.path)

    df = load(args.path)
    dataset_overview(df)
    delay_summary(df)
    class_balance(df)
    group_profile(
        df,
        "OP_UNIQUE_CARRIER",
        f"TOP {args.top} CARRIERS BY VOLUME",
        args.top,
        "carrier",
    )
    group_profile(
        df, "ORIGIN", f"TOP {args.top} ORIGIN AIRPORTS BY VOLUME", args.top, "origin"
    )
    group_profile(
        df,
        ["ORIGIN", "DEST"],
        f"TOP {args.top} ROUTES BY VOLUME",
        args.top,
        "route",
    )
    monthly_trend(df)
    day_of_week(df)
    distance_bands(df)
    print()


if __name__ == "__main__":
    main()
