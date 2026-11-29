import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Default fallbacks to run manually without arguments
DEFAULT_RAW_PATH = "data/raw/bts_22_23.csv"
DEFAULT_PROCESSED_PATH = "data/processed/flights_clean.parquet"

TARGET_COLUMN = "ARR_DELAY_CLASS"

ON_TIME = 1
MODERATE = 2
SEVERE = 3

# New encoding for the arrival delay data
DELAY_CLASS_BY_GROUP = {
    -2: ON_TIME,
    -1: ON_TIME,
    0: ON_TIME,
    1: MODERATE,
    2: MODERATE,
    3: MODERATE,
    **{group: SEVERE for group in range(4, 13)},
}

# Header of the current raw CSV dataset
REQUIRED_RAW_COLUMNS = (
    "DAY_OF_WEEK",
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "ORIGIN_CITY_NAME",
    "ORIGIN_STATE_ABR",
    "DEST",
    "DEST_CITY_NAME",
    "DEST_STATE_ABR",
    "CRS_DEP_TIME",
    "DEP_DELAY_GROUP",
    "DEP_DELAY",
    "CRS_ARR_TIME",
    "ARR_DELAY",
    "ARR_DELAY_GROUP",
    "CANCELLED",
    "DIVERTED",
    "DISTANCE",
)

CATEGORICAL_CODE_COLUMNS = (
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "ORIGIN_STATE_ABR",
    "DEST",
    "DEST_STATE_ABR",
)

LABEL_SOURCE_COLUMN = "ARR_DELAY_GROUP"

# FL_DATE formats: ISO (API requests) and the raw BTS export ("1/3/2022 12:00:00 AM")
ISO_DATE_FORMAT = "%Y-%m-%d"
BTS_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def parse_flight_dates(values, errors="raise"):
    """
    FL_DATE values -> datetime64
    Accepts "2022-01-03", "1/3/2022 12:00:00 AM" (raw BTS) or datetimes
    errors="raise": ValueError instead of just keeping a NaT, so bad dates never
    become NaN features. errors="coerce": invalid -> NaT (used to report bad rows).
    """
    values = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = values
    else:
        text = values.astype(str).str.strip()
        dates = pd.to_datetime(text, format=ISO_DATE_FORMAT, errors="coerce")
        not_iso = dates.isna()
        if not_iso.any():
            dates[not_iso] = pd.to_datetime(
                text[not_iso], format=BTS_DATE_FORMAT, errors="coerce"
            )

    invalid = dates.isna()
    if invalid.any() and errors == "raise":
        raise ValueError(
            f"FL_DATE has {invalid.sum():,} invalid date(s), expected YYYY-MM-DD or"
            f" M/D/YYYY hh:mm:ss AM, e.g. {values[invalid].iloc[0]!r}"
        )
    return dates.dt.normalize()


def validate_raw_columns(flights):
    # If the dataset is not respecting the expected format throw error
    missing = [column for column in REQUIRED_RAW_COLUMNS if column not in flights]
    if missing:
        raise ValueError(
            "raw BTS frame is missing required column(s): " + ", ".join(missing)
        )


def filter_valid_flights(flights):
    # Cleans cancelled/diverted and gives a new label to delays
    cancelled = pd.to_numeric(flights["CANCELLED"], errors="coerce")
    diverted = pd.to_numeric(flights["DIVERTED"], errors="coerce")
    delay_class = pd.to_numeric(flights[LABEL_SOURCE_COLUMN], errors="coerce").map(
        DELAY_CLASS_BY_GROUP
    )

    # Removes the cancelled/diverted and flights without an arrival delay
    keep = cancelled.eq(0) & diverted.eq(0) & delay_class.notna()

    kept = flights.loc[keep].copy()
    kept["FL_DATE"] = parse_flight_dates(kept["FL_DATE"], errors="raise")
    kept[TARGET_COLUMN] = delay_class[keep].to_numpy(dtype="int8")

    # Normalize categorical codes (strip whitespace, uppercase, preserve missing as NaN)
    for col in CATEGORICAL_CODE_COLUMNS:
        if col in kept:
            cleaned = kept[col].astype("string").str.strip().str.upper()
            cleaned = cleaned.mask(cleaned.fillna("") == "")
            kept[col] = cleaned.astype(object).where(cleaned.notna(), pd.NA)

    kept = kept.drop(columns=["CANCELLED", "DIVERTED"])
    return kept


def sort_parquet_by_date(parquet_path, date_column="FL_DATE"):
    """
    Verifies if the Parquet file is sorted chronologically by `date_column`.
    If not, sorts it stably and overwrites the file.
    """
    parquet_path = Path(parquet_path)

    # Read only the date column first to avoid loading the whole dataset unnecessarily
    dates = pq.read_table(parquet_path, columns=[date_column])[date_column].to_pandas()

    if dates.is_monotonic_increasing:
        print(f"Verified: {parquet_path} is already sorted by {date_column}.")
        return

    print(f"Dataset not sorted by {date_column}. Sorting Parquet file...")
    df = pq.read_table(parquet_path).to_pandas()

    # kind="mergesort" is a stable sort: preserves existing order for flights on the same date
    df = df.sort_values(date_column, kind="mergesort").reset_index(drop=True)

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, parquet_path)
    print(f"Successfully sorted and saved {parquet_path}.")


def preprocess_file(raw_path, output_path, chunksize=250_000):
    # Clean raw CSV into parquet in chunks
    # Returns kept rows
    output_path = Path(output_path)

    if output_path.suffix not in {".parquet", ".pq"}:
        raise ValueError(f"output must be a .parquet file, got {output_path.suffix!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    removed_count = 0
    total_kept = 0
    chunk_idx = 0

    try:
        for chunk in pd.read_csv(raw_path, chunksize=chunksize, low_memory=False):
            chunk_idx += 1
            initial_len = len(chunk)

            # Validate columns on the first chunk
            if chunk_idx == 1:
                validate_raw_columns(chunk)

            cleaned = filter_valid_flights(chunk)
            kept_len = len(cleaned)
            chunk_removed = initial_len - kept_len

            removed_count += chunk_removed
            total_kept += kept_len

            print(
                f"Processed chunk {chunk_idx}: {initial_len:,} rows | "
                f"Kept: {kept_len:,} | Removed: {chunk_removed:,}"
            )

            if cleaned.empty:
                continue

            table = pa.Table.from_pandas(cleaned, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)

    finally:
        if writer is not None:
            writer.close()

    print(f"\nProcessing complete. Total rows removed: {removed_count:,}")

    if total_kept > 0:
        sort_parquet_by_date(output_path)

    return total_kept


if __name__ == "__main__":
    # Parser to accept to run with DVC yaml
    parser = argparse.ArgumentParser(
        description="Preprocess raw flight CSV into clean Parquet."
    )
    parser.add_argument(
        "raw_path", nargs="?", default=DEFAULT_RAW_PATH, help="Path to raw dataset"
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default=DEFAULT_PROCESSED_PATH,
        help="Path to output parquet dataset",
    )

    args = parser.parse_args()

    written = preprocess_file(args.raw_path, args.output_path)
    print(f"Successfully wrote {written:,} clean rows to {args.output_path}")
