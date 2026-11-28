"""Join logged predictions with ground-truth answers on request_id (one row per request).

Only requests that have BOTH a prediction record and an answer record go to data/joined/.
Unmatched records wait in data/pending/ (local to VM1, not tracked by DVC) until their
counterpart arrives in a later batch.

Each request keeps its list columns: `instances` and `predictions` (from VM2's prediction log)
and `actuals` (from the answer log), all in the same order. Explode them when building
training data.

Safe to re-run: requests already present in data/joined/ are never written twice.
"""

import glob
import json
import os
from datetime import UTC, datetime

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
    # flatten nested dicts only; lists (instances, predictions, actuals) are kept as-is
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
    labels = combine(
        [load(LABEL_PENDING), read_jsonl(label_files)], sort_col="received_at"
    )

    # Idempotency: ignore anything already written to data/joined/ by an earlier run.
    done = set()
    for f in glob.glob(f"{JOINED_DIR}/*.parquet"):
        done.update(pd.read_parquet(f, columns=["request_id"])["request_id"])
    preds = preds[~preds["request_id"].isin(done)]
    labels = labels[~labels["request_id"].isin(done)]

    if preds.empty or labels.empty:
        merged = preds.iloc[0:0]
    else:
        merged = preds.merge(
            labels[["request_id", "received_at", "actuals"]].rename(
                columns={"received_at": "label_received_at"}
            ),
            on="request_id",
            how="inner",
        )

    # Quarantine requests whose answer list length differs from the prediction list:
    # the labels cannot be matched to flights safely.
    if merged.empty:
        joined, bad = merged, merged
    else:
        mismatch = merged["predictions"].map(len) != merged["actuals"].map(len)
        joined, bad = merged[~mismatch], merged[mismatch]

    # 1) write the joined batch, 2) update pending, 3) delete staging files
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    if not joined.empty:
        tmp = f"{JOINED_DIR}/joined_{stamp}.parquet.tmp"
        joined.to_parquet(tmp, index=False)
        os.replace(tmp, f"{JOINED_DIR}/joined_{stamp}.parquet")
    if not bad.empty:
        bad.to_parquet(f"{PENDING_DIR}/mismatched_{stamp}.parquet", index=False)
        print(
            f"WARNING: {len(bad)} request(s) had different prediction/answer counts; "
            f"quarantined in {PENDING_DIR}/mismatched_{stamp}.parquet"
        )

    matched = set(merged["request_id"]) if not merged.empty else set()
    save_or_remove(preds[~preds["request_id"].isin(matched)], PRED_PENDING)
    save_or_remove(labels[~labels["request_id"].isin(matched)], LABEL_PENDING)

    for path in pred_files + label_files:
        os.remove(path)

    print(
        f"joined={len(joined)} mismatched={len(bad)} "
        f"pending_predictions={len(preds) - len(matched)} pending_labels={len(labels) - len(matched)}"
    )


if __name__ == "__main__":
    main()
