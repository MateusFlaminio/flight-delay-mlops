# Live Inference Data Tracking (VM2 → VM1 with DVC)

## Overview

Live predictions and their delayed ground-truth labels are captured on **VM2**
without adding latency to `/classify`. **VM1** pulls both streams, joins them, and
versions only the fully joined data with **DVC** (Cloudflare R2 remote). Services run
in Docker; file rotation, `rsync` and scheduling run on the host OS with cron.

* **VM2 (serving, Prometheus, Grafana):** serves predictions, accepts labels, and
  appends each to its own local JSONL file. Holds no DVC/R2 credentials and no SSH
  access to VM1.
* **VM1 (MLflow, DVC):** pulls completed batches from VM2, joins predictions with
  labels, writes Parquet and versions/uploads the joined data via DVC.

> This pipeline uses the **batch-level** logs (`active.jsonl`, `active_labels.jsonl`).
> The API also writes a **per-flight** request log (`requests-YYYY-MM-DD.jsonl`, see
> [`api_reference.md`](api_reference.md)), which is used by drift detection and
> `src/monitoring/evaluation.py`, not by this pipeline.

---

## Relevant files

| Path | Role |
| ---- | ---- |
| `serving/app.py` | `/classify` and `/labels` write the batch logs (`log_inference`) |
| `infrastructure/vm2_production/docker-compose.yml` | Mounts `<repo>/data/inference` into the API at `/app/data/inference` (`INFERENCE_LOG_DIR`) |
| `infrastructure/vm2_production/scripts/vm2_setup.sh` | VM2: creates the data folders, rotation script and hourly cron |
| `infrastructure/vm1_tracking/scripts/dvc_setup.sh` | VM1: SSH link to VM2, pull + ingest cron jobs |
| `infrastructure/vm1_tracking/scripts/ingest.sh` | Ingest job entrypoint (join → `dvc add` → `dvc push` → local commit) |
| `infrastructure/vm1_tracking/scripts/join_and_stage.py` | Join logic |
| `infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh` | Workflows 2 and 5: copy the committed `data/joined.dvc` into the runner's checkout |
| `training/entrypoint.sh` | Training container: `dvc pull data/joined` when the pointer is there |
| `infrastructure/vm1_tracking/Dockerfile.dvc-worker` | Job image: Python 3.14, `dvc[s3]`, pandas, pyarrow |

Folders on VM1 (repo root): `staging/` (pulled files), `data/joined/` (DVC-tracked),
`data/sandbox/` and `data/pending/` (local only, git-ignored), `logs/` (cron output).

---

## End-to-end workflow

1. **Predict and log (VM2, API container).** After answering, a background task
   appends one JSON line **per batch** to `active.jsonl`. The file is opened and
   closed on every write so rotation is safe.
2. **Receive labels (VM2).** `POST /labels` appends one line per request to
   `active_labels.jsonl`. If the write fails the endpoint returns 500 so the sender
   retries. Labels can arrive hours or days later and in any order.
3. **Rotate (VM2 host cron, every hour at :00).** Each non-empty active file is moved
   to `ready/batch_<ts>.jsonl` or `ready/labels_<ts>.jsonl`, first as `.tmp` and
   renamed after 5 s, so VM1 never pulls a half-written file.
4. **Pull (VM1 host cron, every 30 min).** `rsync --remove-source-files` copies only
   `*.jsonl` from VM2's `ready/` into `staging/` over SSH (VM1 → VM2 only).
5. **Join and version (VM1 host cron at :05 and :35).** Runs
   `docker compose --profile jobs run --rm dvc-worker sh infrastructure/vm1_tracking/scripts/ingest.sh`:
   1. Load new `staging/*.jsonl` plus anything still pending.
   2. Skip `request_id`s already written to `data/joined/` or `data/sandbox/` (idempotent).
   3. Inner-join predictions and labels on `request_id`; the latest record per
      `request_id` wins. `mode` comes from the label, then the prediction, default `live`.
   4. Quarantine requests whose `predictions`, `instances`, `labels` or `outcomes`
      lengths disagree → `data/pending/mismatched_<ts>.parquet`.
   5. Write live rows to `data/joined/joined_<ts>.parquet` and sandbox rows to
      `data/sandbox/sandbox_<ts>.parquet`.
   6. Keep unmatched rows in `data/pending/predictions.parquet` / `labels.parquet`.
   7. Delete the processed staging files.
   8. `dvc add data/joined`, `dvc push`, and commit `data/joined.dvc` to Git
      **locally** as `vm1-ingest` (not pushed).

All jobs use `flock` so runs never overlap, and log to `logs/pull.log` /
`logs/ingest.log` (VM1) and `~/rotate_inference.log` (VM2).

---

## How training gets the live data

The pointer `data/joined.dvc` is committed only in VM1's own clone. The GitHub runner's
checkout of workflows 2 and 5 is a different folder, so before training:

1. **Copy the pointer.** `fetch_joined_pointer.sh` reads `git show HEAD:data/joined.dvc` from
   `vars.VM1_REPO_DIR` and writes it into the checkout.
   - It takes the **committed** pointer, not the working-tree file. `ingest.sh` commits only
     after `dvc push` succeeded, while `dvc add` rewrites the file before the push.
   - It uses `git -c safe.directory=…`, because the clone belongs to another user.
   - If the variable is unset, the folder isn't a clone's root, or no pointer is committed yet,
     it prints a warning and training uses the 2022–23 data only.
2. **Pull the data.** The training container (`training/entrypoint.sh`) runs
   `dvc pull data/joined` when the pointer exists, **without** `--allow-missing`. A pointer
   whose data isn't on R2 fails the run instead of silently training without live data.
3. **Train on it.** `train.py` adds the live flights (`src/data/live_data.py`, never sandbox
   rows). It logs `live_data_md5` and `n_final_train_live`, and prints
   `live rows in the registered model: N`. Workflow 5 shows N in its job summary and warns when
   it is 0.

`actions/checkout` cleans the workspace on every run, so a copied pointer never carries over
to the next run.

---

## Logged schemas

**Prediction line (`active.jsonl` → `batch_*.jsonl`)**

| Field | Description |
| ----- | ----------- |
| `request_id` | From the request body |
| `timestamp` | UTC ISO-8601 time the batch was served |
| `model_name` | Registered MLflow model name |
| `model_version` | MLflow version that served the batch |
| `mode` | `live` or `sandbox` |
| `instances` | List of the validated input flights |
| `predictions` | List of predicted classes, aligned with `instances` |

**Label line (`active_labels.jsonl` → `labels_*.jsonl`)**

| Field | Description |
| ----- | ----------- |
| `request_id` | Matches the `/classify` request |
| `mode` | `live` or `sandbox` |
| `received_at` | UTC ISO-8601 time the labels were received |
| `labels` | List of true classes, aligned with the request's instances |
| `outcomes` | Optional list of post-flight outcome records |

Older label files with an `actuals` column are renamed to `labels` on ingest.

**Joined Parquet (`data/joined/joined_<ts>.parquet`)**: one row per request with the
prediction fields plus `labels`, `outcomes` and `label_received_at`. The list columns
are position-aligned; explode them to get one row per flight when building training data.

---

## Setup

**VM2** (from inside the repo):

```bash
DATA_DIR="$(git rev-parse --show-toplevel)/data/inference" \
  bash infrastructure/vm2_production/scripts/vm2_setup.sh
sudo ufw allow from <vm1_ip> to any port 22
```

`DATA_DIR` must be the folder the compose file mounts (`<repo>/data/inference`); the
script's default (`<repo>/serving/data/inference`) does not match it.

**VM1:**

```bash
cd infrastructure/vm1_tracking
docker compose --profile jobs build dvc-worker   # AWS_* keys in .env
bash scripts/dvc_setup.sh <vm2_user> <vm2_ip> <repo_on_vm2>/data/inference/ready
```

Both scripts are idempotent and can be re-run.

**GitHub** (once, repository admin): set the repository variable `VM1_REPO_DIR` to the
absolute path of this VM1 clone. The runner's user must be able to read it, including `.git`.

---

## Security notes

* VM2 holds no R2/DVC credentials and no SSH key for VM1.
* VM2 accepts SSH only from VM1's IP.
* `/labels` is currently **not authenticated**. Bad labels would end up in versioned
  data (and later in training), so an API key check is on the backlog
  ([`improvements.md`](improvements.md)).

---

## Known limits

* `data/pending/` exists only on VM1's disk and is not backed up; unmatched rows are
  lost if it is deleted.
* Predictions that never receive labels stay pending indefinitely (no expiry rule).
* The `data/joined.dvc` commits on VM1 are local, and never reach GitHub. Training doesn't
  need them there: workflows 2 and 5 copy the pointer from VM1's clone (see above). The git
  history of which live version a model used is therefore in MLflow (`live_data_md5`), not
  in GitHub.
* Prediction probabilities are not stored per request; only class counts are exposed
  as Prometheus metrics.
* A label sent for an already-joined `request_id` is ignored.

---

## Alternatives considered

* **SQLite (WAL mode) on VM2:** an alternative to JSONL if many writers risk interleaving lines.
* **Direct Parquet on VM2:** avoided because Parquet is inefficient for single-request appends; conversion is deferred to VM1.
* **Direct upload from VM2 to R2:** avoided to keep credentials off the public-facing server and keep network issues away from API health.
* **Joining on VM2:** avoided because labels arrive late and out of order, and VM1 holds the versioned history and can re-run the join.
* **Message queue (Kafka / RabbitMQ / Redis Streams):** better for high-throughput clusters, too much overhead for a 2-VM setup.
* **Push from VM2 to VM1:** viable, but pulling from VM1 means VM2 needs no SSH key for VM1.
* **Cron inside containers:** avoided; host cron is simpler and keeps SSH and cron daemons out of application containers.
