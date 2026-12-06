"""Live flights whose labels were released -> extra training rows.

Where they come from: the VM1 ingest job (infrastructure/vm1_tracking/scripts/
join_and_stage.py) joins every /classify batch with its /labels batch and writes
LIVE requests to data/joined/*.parquet (versioned with DVC). Each row there is one
request, with the list columns `instances` (the 10 API fields per flight) and
`labels` (the released class per flight), aligned by position.

Sandbox data is a test set and is NEVER returned from here:
- the ingest job already writes sandbox requests to data/sandbox/ instead,
- load_live_flights() refuses a directory under data/sandbox,
- and drops (and reports) any row whose mode is not "live".

Training uses these rows like the 2022-23 flights: for the classifier and for the
delay history (src/features/delay_history.py), so the history keeps up with the
newest released months after every retrain.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import (
    MODERATE,
    ON_TIME,
    SEVERE,
    TARGET_COLUMN,
    parse_flight_dates,
)

LIVE_DIR = ROOT / "data/joined"
SOURCE_COLUMN = "SOURCE"  # "bts" (2022-23 dataset) or "live" (released labels)
LIVE_MODE = "live"
SOURCES = ["bts", LIVE_MODE]

CLASS_BY_LABEL = {
    "on_time": ON_TIME,
    "moderate_delay": MODERATE,
    "severe_delay": SEVERE,
}

# A flight that appears more than once (several sources or rounds) is kept once
DEDUP_COLUMNS = ["FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]


def live_files(directory=LIVE_DIR):
    """The joined Parquet files, oldest first (their names carry the ingest time)."""
    directory = Path(directory)
    if "sandbox" in directory.resolve().parts:
        raise ValueError(f"{directory} is sandbox data: test only, never trained on")
    return sorted(directory.glob("*.parquet")) if directory.is_dir() else []


def live_data_version(files):
    """md5 over the joined files (name + content): which live data a run used."""
    if not files:
        return "none"
    digest = hashlib.md5()
    for path in files:
        digest.update(Path(path).name.encode())
        digest.update(hashlib.md5(Path(path).read_bytes()).digest())
    return digest.hexdigest()


def load_live_flights(columns, directory=LIVE_DIR, files=None):
    """
    data/joined -> one row per flight: `columns` (the API fields), the label as a
    class number (TARGET_COLUMN) and SOURCE = "live". Empty frame when there is
    no live data yet.
    """
    files = live_files(directory) if files is None else files
    empty = pd.DataFrame(columns=[*columns, TARGET_COLUMN, SOURCE_COLUMN])
    if not files:
        return empty

    requests = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    mode = requests.get("mode", pd.Series(LIVE_MODE, index=requests.index))
    not_live = mode.fillna(LIVE_MODE) != LIVE_MODE
    if not_live.any():
        print(
            f"      dropped {int(not_live.sum())} non-live request(s) (sandbox = test only)"
        )
        requests = requests[~not_live]
    if requests.empty:
        return empty

    pairs = requests[["instances", "labels"]].explode(["instances", "labels"])
    pairs = pairs[pairs["instances"].notna()]
    flights = pd.DataFrame(pairs["instances"].tolist())
    missing = [column for column in columns if column not in flights]
    if missing:
        raise ValueError(f"live instances are missing column(s): {missing}")

    flights = flights[list(columns)].copy()
    flights["FL_DATE"] = parse_flight_dates(flights["FL_DATE"])
    flights[TARGET_COLUMN] = pairs["labels"].map(CLASS_BY_LABEL).to_numpy()
    flights[SOURCE_COLUMN] = LIVE_MODE
    unknown = flights[TARGET_COLUMN].isna()
    if unknown.any():
        print(
            f"      dropped {int(unknown.sum())} live flight(s) with an unknown label"
        )
        flights = flights[~unknown]
    flights[TARGET_COLUMN] = flights[TARGET_COLUMN].astype("int8")
    return flights.reset_index(drop=True)


def source_values(source, n):
    """SOURCE column of n rows as a small category ("bts" / "live")."""
    codes = np.full(n, SOURCES.index(source), dtype="int8")
    return pd.Categorical.from_codes(codes, categories=SOURCES)


def align_categories(bts, live):
    """
    Give live text columns the same category dtype as the (memory-lean) BTS
    frame, adding any code BTS has never seen. Otherwise concatenating a
    category column with a text column turns the whole column (13M rows) back
    into Python strings.
    """
    live = live.copy()
    for column in bts.columns:
        dtype = bts[column].dtype
        if not isinstance(dtype, pd.CategoricalDtype) or column == SOURCE_COLUMN:
            continue
        values = pd.Index(live[column].dropna().unique())
        new = values.difference(dtype.categories)
        if len(new):
            bts[column] = bts[column].cat.add_categories(new)
        live[column] = live[column].astype(bts[column].dtype)
    return bts, live


def combine_flights(bts, live):
    """
    2022-23 flights + live flights, each flight once. The BTS dataset wins over
    live rows, and the first live copy wins over later ones. Category columns of
    `bts` stay categories.
    """
    bts = bts.assign(**{SOURCE_COLUMN: source_values("bts", len(bts))})
    if live is None or live.empty:
        return bts.reset_index(drop=True)
    # Live dates are parsed; parse the BTS ones too so the column has one type
    bts["FL_DATE"] = parse_flight_dates(bts["FL_DATE"])
    live = live[bts.columns].assign(**{SOURCE_COLUMN: source_values("live", len(live))})
    bts, live = align_categories(bts, live)
    combined = pd.concat([bts, live], ignore_index=True)
    return combined.drop_duplicates(DEDUP_COLUMNS, keep="first").reset_index(drop=True)
