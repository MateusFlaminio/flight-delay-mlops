"""Join logged predictions with ground-truth labels and outcomes on request_id.

Only live requests that have BOTH a prediction record and a label record go to
data/joined/ (tracked by DVC). Sandbox requests (mode == "sandbox") are written
to data/sandbox/ (git-ignored) so end-to-end joins can be verified without
polluting live training data. Unmatched records wait in data/pending/ (local to
VM1, not tracked by DVC) until their counterpart arrives in a later batch.

Each joined row preserves the batch list columns: ``instances`` and
``predictions`` (from /classify) plus ``labels`` and ``outcomes`` (from
/labels), all aligned by position. Explode them when building training data.

Safe to re-run: requests already written to data/joined/ or data/sandbox/ are
never written twice.
"""

import glob
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

STAGING = "staging"
JOINED_DIR = "data/joined"
SANDBOX_DIR = "data/sandbox"
PENDING_DIR = "data/pending"
PRED_PENDING = f"{PENDING_DIR}/predictions.parquet"
LABEL_PENDING = f"{PENDING_DIR}/labels.parquet"


def read_jsonl(paths: list[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    # Flatten nested dicts only; list columns (instances, predictions, labels, outcomes) stay as-is.
    return pd.json_normalize(rows, sep="_") if rows else pd.DataFrame()


def load(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


def save_or_remove(df: pd.DataFrame, path: str) -> None:
    """Atomic write; remove the file when there is nothing pending."""
    if df.empty:
        if os.path.exists(path):
            os.remove(path)
        return
    tmp = f"{path}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_batch(df: pd.DataFrame, directory: str, prefix: str, stamp: str) -> None:
    """Atomically write a Parquet batch if non-empty."""
    if df.empty:
        return
    os.makedirs(directory, exist_ok=True)
    tmp = f"{directory}/{prefix}_{stamp}.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, f"{directory}/{prefix}_{stamp}.parquet")


def combine(frames: list[pd.DataFrame], sort_col: str | None = None) -> pd.DataFrame:
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["request_id"])
    df = pd.concat(frames, ignore_index=True)
    if sort_col and sort_col in df.columns:
        df = df.sort_values(sort_col)
    return df.drop_duplicates("request_id", keep="last")  # latest record wins


def _seq_len(value: Any) -> int | None:
    """Return length of a list/array sequence, or None if null/missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return len(value)
    return None


def _has_length_mismatch(row: pd.Series) -> bool:
    pred_len = _seq_len(row.get("predictions"))
    label_len = _seq_len(row.get("labels"))
    if pred_len is None or label_len is None or pred_len != label_len:
        return True

    inst_len = _seq_len(row.get("instances"))
    if inst_len is not None and inst_len != pred_len:
        return True

    outcome_len = _seq_len(row.get("outcomes"))
    return bool(
        outcome_len is not None and outcome_len > 0 and outcome_len != label_len
    )


def _load_done_ids(*directories: str) -> set[str]:
    done: set[str] = set()
    for directory in directories:
        for path in glob.glob(f"{directory}/*.parquet"):
            done.update(pd.read_parquet(path, columns=["request_id"])["request_id"])
    return done


def main() -> None:
    pred_files = sorted(glob.glob(f"{STAGING}/batch_*.jsonl"))
    label_files = sorted(glob.glob(f"{STAGING}/labels_*.jsonl"))
    os.makedirs(JOINED_DIR, exist_ok=True)
    os.makedirs(SANDBOX_DIR, exist_ok=True)
    os.makedirs(PENDING_DIR, exist_ok=True)

    preds = combine([load(PRED_PENDING), read_jsonl(pred_files)], sort_col="timestamp")
    labels = combine(
        [load(LABEL_PENDING), read_jsonl(label_files)], sort_col="received_at"
    )

    # Support legacy label files that used "actuals" before aligning with /labels ("labels").
    if "labels" not in labels.columns and "actuals" in labels.columns:
        labels = labels.rename(columns={"actuals": "labels"})
    if not labels.empty and "outcomes" not in labels.columns:
        labels["outcomes"] = None
    if not labels.empty and "mode" not in labels.columns:
        labels["mode"] = None
    if not preds.empty and "mode" not in preds.columns:
        preds["mode"] = None

    # Idempotency: ignore anything already written to data/joined/ or data/sandbox/.
    done = _load_done_ids(JOINED_DIR, SANDBOX_DIR)
    preds = preds[~preds["request_id"].isin(done)]
    labels = labels[~labels["request_id"].isin(done)]

    if preds.empty or labels.empty:
        merged = preds.iloc[0:0]
    else:
        label_cols = labels[
            ["request_id", "received_at", "labels", "outcomes", "mode"]
        ].rename(columns={"received_at": "label_received_at", "mode": "label_mode"})
        merged = preds.merge(label_cols, on="request_id", how="inner")
        # Prefer explicit label mode, fall back to prediction mode, default to "live".
        merged["mode"] = (
            merged["label_mode"].combine_first(merged["mode"]).fillna("live")
        )
        merged = merged.drop(columns=["label_mode"])

    # Quarantine requests whose prediction, instance, label, or outcome counts disagree.
    if merged.empty:
        valid, bad = merged, merged
    else:
        mismatch = merged.apply(_has_length_mismatch, axis=1)
        valid, bad = merged[~mismatch], merged[mismatch]

    if valid.empty:
        joined_live, joined_sandbox = valid, valid
    else:
        is_live = valid["mode"] == "live"
        joined_live = valid[is_live]
        joined_sandbox = valid[~is_live]

    # 1) Write joined live/sandbox batches, 2) update pending, 3) delete staging files.
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    write_batch(joined_live, JOINED_DIR, "joined", stamp)
    write_batch(joined_sandbox, SANDBOX_DIR, "sandbox", stamp)
    if not bad.empty:
        write_batch(bad, PENDING_DIR, "mismatched", stamp)
        print(
            f"WARNING: {len(bad)} request(s) had mismatched prediction/label/outcome counts; "
            f"quarantined in {PENDING_DIR}/mismatched_{stamp}.parquet"
        )

    matched = set(merged["request_id"]) if not merged.empty else set()
    save_or_remove(preds[~preds["request_id"].isin(matched)], PRED_PENDING)
    save_or_remove(labels[~labels["request_id"].isin(matched)], LABEL_PENDING)

    for path in pred_files + label_files:
        os.remove(path)

    print(
        f"joined_live={len(joined_live)} joined_sandbox={len(joined_sandbox)} "
        f"mismatched={len(bad)} pending_predictions={len(preds) - len(matched)} "
        f"pending_labels={len(labels) - len(matched)}"
    )


if __name__ == "__main__":
    main()
