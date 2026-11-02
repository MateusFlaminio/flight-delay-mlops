import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Default fallbacks to run manually without arguments
DEFAULT_RAW_PATH = "data/raw/bts_22_23.csv"
DEFAULT_PROCESSED_PATH = "data/processed/flights_clean.parquet"

TARGET_COLUMN = "ARR_DELAY_CLASS"

EARLY = 0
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
    "DEST",
    "DEST_CITY_NAME",
    "CRS_DEP_TIME",
    "DEP_DELAY_GROUP",
    "CRS_ARR_TIME",
    "ARR_DELAY_GROUP",
    "CANCELLED",
    "DIVERTED",
    "DISTANCE",
)

LABEL_SOURCE_COLUMN = "ARR_DELAY_GROUP"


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
    kept[TARGET_COLUMN] = delay_class[keep].to_numpy(dtype="int8")
    kept = kept.drop(columns=["CANCELLED", "DIVERTED"])
    return kept


def preprocess_file(raw_path, output_path, chunksize=250_000):
    # Clean raw CSV into parquet in chunks
    # Returns removed rows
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
