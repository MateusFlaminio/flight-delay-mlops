"""Join logged predictions with ground-truth labels. Only rows that have BOTH go to data/joined/.

Unmatched predictions and labels wait in data/pending/ (local to VM1, not tracked by DVC)
until their counterpart arrives in a later batch.

Safe to re-run: rows already present in data/joined/ are never written twice.
"""
import glob
import json
import os
from datetime import datetime, timezone

import pandas as pd

STAGING = "staging"
JOINED_DIR = "data/joined"
PENDING_DIR = "data/pending"
PRED_PENDING = f"{PENDING_DIR}/predictions.parquet"
LABEL_PENDING = f"{PENDING_DIR}/labels.parquet"


def read_jsonl(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    # flatten nested dicts: batch.ORIGIN -> batch_ORIGIN
    return pd.json_normalize(rows, sep="_") if rows else pd.DataFrame()


def load(path):
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


def save_or_remove(df, path):
    """Atomic write; remove the file when there is nothing pending."""
    if df.empty:
        if os.path.exists(path):
            os.remove(path)
        return
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def combine(frames, sort_col=None):
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["request_id"])
    df = pd.concat(frames, ignore_index=True)
    if sort_col:
        df = df.sort_values(sort_col)
    return df.drop_duplicates("request_id", keep="last")  # latest record wins


def main():
    pred_files = sorted(glob.glob(f"{STAGING}/batch_*.jsonl"))
    label_files = sorted(glob.glob(f"{STAGING}/labels_*.jsonl"))
    os.makedirs(JOINED_DIR, exist_ok=True)
    os.makedirs(PENDING_DIR, exist_ok=True)

    preds = combine([load(PRED_PENDING), read_jsonl(pred_files)])
    labels = combine([load(LABEL_PENDING), read_jsonl(label_files)], sort_col="received_at")

    # Idempotency: ignore anything already written to data/joined/ by an earlier run.
    done = set()
    for f in glob.glob(f"{JOINED_DIR}/*.parquet"):
        done.update(pd.read_parquet(f, columns=["request_id"])["request_id"])
    preds = preds[~preds["request_id"].isin(done)]
    labels = labels[~labels["request_id"].isin(done)]

    if preds.empty or labels.empty:
        joined = preds.iloc[0:0]
    else:
        joined = preds.merge(
            labels[["request_id", "received_at", "actual"]].rename(
                columns={"received_at": "label_received_at"}
            ),
            on="request_id",
            how="inner",
        )

    # 1) write the joined batch, 2) update pending, 3) delete staging files
    if not joined.empty:
        name = datetime.now(timezone.utc).strftime("joined_%Y%m%d_%H%M%S.parquet")
        tmp = f"{JOINED_DIR}/{name}.tmp"
        joined.to_parquet(tmp, index=False)
        os.replace(tmp, f"{JOINED_DIR}/{name}")

    matched = set(joined["request_id"]) if not joined.empty else set()
    save_or_remove(preds[~preds["request_id"].isin(matched)], PRED_PENDING)
    save_or_remove(labels[~labels["request_id"].isin(matched)], LABEL_PENDING)

    for path in pred_files + label_files:
        os.remove(path)

    print(
        f"joined={len(joined)} pending_predictions={len(preds) - len(matched)} "
        f"pending_labels={len(labels) - len(matched)}"
    )


if __name__ == "__main__":
    main()