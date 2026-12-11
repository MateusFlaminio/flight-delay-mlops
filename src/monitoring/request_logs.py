"""Streaming access to the API's per-flight request logs, and their retention.

serving/request_log.py writes one JSON line per classified flight to
requests-YYYY-MM-DD.jsonl in REQUEST_LOG_DIR. On VM2 that is about 150 MB a day,
mostly sandbox traffic, so the monitoring jobs never load whole files into pandas:
they stream the lines, drop sandbox rows before parsing them (``live_only``), and
keep only the columns they need.

Retention: days older than ``--compress-after-days`` are gzipped in place
(requests-YYYY-MM-DD.jsonl.gz, about a tenth of the size); every reader here
accepts both forms. ``--delete-after-days`` (0 = never) removes old days for good.

    python -m src.monitoring.request_logs --log-dir /data/request_logs \\
        --compress-after-days 8 [--delete-after-days 0]
"""

import argparse
import gzip
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import IO

import pandas as pd

logger = logging.getLogger(__name__)

REQUEST_LOG_PREFIX = "requests-"
PLAIN_SUFFIX = ".jsonl"
GZIP_SUFFIX = ".jsonl.gz"
# json.dumps writes the mode as '"mode": "sandbox"'; inside a string value the quotes
# would be escaped, so this substring only matches the field itself
_SANDBOX_MARKERS = ('"mode": "sandbox"', '"mode":"sandbox"')
DEFAULT_COMPRESS_AFTER_DAYS = 8  # above the 7-day drift window and label lookback


def _stem(path: Path) -> str:
    """'requests-2026-12-09' for both requests-2026-12-09.jsonl and .jsonl.gz."""
    name = path.name
    for suffix in (GZIP_SUFFIX, PLAIN_SUFFIX):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def log_file_date(path: Path, prefix: str = REQUEST_LOG_PREFIX) -> date | None:
    """UTC date in a log file's name, or None if the name doesn't parse."""
    try:
        return date.fromisoformat(_stem(path).removeprefix(prefix))
    except ValueError:
        return None


def list_log_files(log_dir: str | Path, prefix: str = REQUEST_LOG_PREFIX) -> list[Path]:
    """Log files in ``log_dir``, plain or gzipped, one per day, sorted by name.

    If a day exists in both forms (compression interrupted before the plain file
    was removed), the plain file is the one read.
    """
    directory = Path(log_dir)
    by_stem: dict[str, Path] = {}
    for path in directory.glob(f"{prefix}*{GZIP_SUFFIX}"):
        by_stem[_stem(path)] = path
    for path in directory.glob(f"{prefix}*{PLAIN_SUFFIX}"):
        by_stem[_stem(path)] = path  # the plain file wins
    return [by_stem[stem] for stem in sorted(by_stem)]


def open_log(path: Path) -> IO[str]:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def _is_live(row: dict) -> bool:
    """Live traffic, or a legacy row without a mode (same rule as evaluation)."""
    mode = row.get("mode")
    return mode is None or str(mode).strip().lower() == "live"


def iter_log_rows(
    paths: Iterable[Path],
    *,
    live_only: bool = True,
    line_filter: Callable[[str], bool] | None = None,
) -> Iterator[dict]:
    """Yield the JSON object of each line, skipping blank or malformed lines.

    With ``live_only``, sandbox lines are dropped, most of them before parsing.
    ``line_filter(line)`` returning False skips a line without parsing it.
    """
    for path in paths:
        with open_log(path) as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if live_only and any(marker in line for marker in _SANDBOX_MARKERS):
                    continue
                if line_filter is not None and not line_filter(line):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed line %d in %s", number, path)
                    continue
                if not isinstance(row, dict) or (live_only and not _is_live(row)):
                    continue
                yield row


def rows_to_frame(
    rows: Iterable[dict], columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Build a DataFrame column by column (no list of dicts held in memory).

    ``columns`` keeps only those keys; rows missing a key get None there.
    """
    wanted = set(columns) if columns is not None else None
    data: dict[str, list] = {}
    n_rows = 0
    for row in rows:
        for key, value in row.items():
            if wanted is not None and key not in wanted:
                continue
            column = data.get(key)
            if column is None:
                column = data[key] = [None] * n_rows
            column.append(value)
        n_rows += 1
        for column in data.values():
            if len(column) < n_rows:
                column.append(None)
    return pd.DataFrame(data, index=pd.RangeIndex(n_rows))


def read_log_rows(
    paths: Iterable[Path],
    *,
    live_only: bool = True,
    columns: Sequence[str] | None = None,
    line_filter: Callable[[str], bool] | None = None,
) -> pd.DataFrame:
    """Stream ``paths`` into one DataFrame of the rows (and columns) kept."""
    return rows_to_frame(
        iter_log_rows(paths, live_only=live_only, line_filter=line_filter), columns
    )


def _older_than(path: Path, days: int, today: date) -> bool:
    file_date = log_file_date(path)
    return file_date is not None and file_date < today - timedelta(days=days)


def compress_old_logs(
    log_dir: str | Path, *, older_than_days: int, today: date | None = None
) -> list[Path]:
    """Gzip the plain request logs of days more than ``older_than_days`` ago.

    Atomic per file: the .gz is written under a temporary name, renamed, and only
    then is the plain file removed. Today's file is never touched (the API appends
    to it). Returns the new .gz files.
    """
    if older_than_days < 1:
        raise ValueError("older_than_days must be at least one")
    today = today or datetime.now(UTC).date()
    directory = Path(log_dir)
    for stale in directory.glob(f"{REQUEST_LOG_PREFIX}*{GZIP_SUFFIX}.tmp"):
        stale.unlink(missing_ok=True)  # left by an interrupted run

    compressed = []
    for plain in sorted(directory.glob(f"{REQUEST_LOG_PREFIX}*{PLAIN_SUFFIX}")):
        if not _older_than(plain, older_than_days, today):
            continue
        target = plain.with_name(_stem(plain) + GZIP_SUFFIX)
        tmp = target.with_name(target.name + ".tmp")
        with plain.open("rb") as source, gzip.open(tmp, "wb") as sink:
            shutil.copyfileobj(source, sink)
        os.replace(tmp, target)
        plain.unlink()
        compressed.append(target)
    return compressed


def delete_old_logs(
    log_dir: str | Path, *, older_than_days: int, today: date | None = None
) -> list[Path]:
    """Delete request logs (plain or gzipped) of days more than ``older_than_days`` ago."""
    if older_than_days < 1:
        raise ValueError("older_than_days must be at least one")
    today = today or datetime.now(UTC).date()
    deleted = []
    for pattern in (f"*{PLAIN_SUFFIX}", f"*{GZIP_SUFFIX}"):
        for path in sorted(Path(log_dir).glob(f"{REQUEST_LOG_PREFIX}{pattern}")):
            if _older_than(path, older_than_days, today):
                path.unlink()
                deleted.append(path)
    return deleted


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compress (and optionally delete) old API request logs"
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=os.getenv("REQUEST_LOG_DIR", "request_logs"),
    )
    parser.add_argument(
        "--compress-after-days",
        type=int,
        default=DEFAULT_COMPRESS_AFTER_DAYS,
        help="Gzip the logs of days older than this (0 = never)",
    )
    parser.add_argument(
        "--delete-after-days",
        type=int,
        default=0,
        help="Delete the logs of days older than this (0 = never)",
    )
    args = parser.parse_args(argv)

    deleted = (
        delete_old_logs(args.log_dir, older_than_days=args.delete_after_days)
        if args.delete_after_days > 0
        else []
    )
    compressed = (
        compress_old_logs(args.log_dir, older_than_days=args.compress_after_days)
        if args.compress_after_days > 0
        else []
    )
    for path in compressed:
        print(f"Compressed {path.name}")
    for path in deleted:
        print(f"Deleted {path.name}")


if __name__ == "__main__":
    main()
