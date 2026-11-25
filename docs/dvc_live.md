# Live Inference Data Tracking Pipeline (Dockerized 2-VM Setup)

## Architecture Overview
Live predictions and, later, ground-truth answers are captured on **VM2** without adding latency to predictions. **VM1** pulls both streams, joins them, and versions only the fully joined data with **DVC** (backed by S3). Both VMs run their services in Docker, while the host OS handles file rotation, `rsync` and scheduling (cron).

* **VM2 (Inference & Prometheus, Docker):** Serves predictions, accepts ground-truth answers, and appends each to its own local log file. Holds no AWS/S3 credentials and no SSH access to VM1.
* **VM1 (MLflow & DVC, Docker):** Pulls completed batches from VM2, joins predictions with answers, converts to Parquet, and versions/uploads the joined data to S3 via DVC.

Prediction probabilities are not logged to files; they are tracked through Prometheus metrics.

---

## Repository Layout (single Git + DVC repo at the root)
* `infrastructure/vm1_tracking/`: VM1 compose file (Postgres, MLflow, `dvc-worker` job service), `.env`
* `infrastructure/vm2_production/`: VM2 compose file
* `serving/`: API (`/classify`, `/labels`) and its Dockerfile, reused by `dvc-worker`
* `scripts/`: `ingest.sh` (job entrypoint), `join_and_stage.py` (join logic)
* `staging/`: where pulled `.jsonl` files land (git-ignored)
* `data/joined/`: joined Parquet batches, tracked by DVC
* `data/pending/`: unmatched rows waiting for their counterpart (local, git-ignored)
* Git holds only code and the small `.dvc` pointer files; data lives in S3.

---

## Docker Setup

**VM2 (inference container):** bind-mount a host folder so logs survive restarts and stay reachable by host cron and `rsync`: `/var/data/inference` to `/app/data/inference`. The container user and the host user both need write access to it.

**VM1 (`dvc-worker`):** a job container, not a long-running service. It sits behind a compose profile and is started with `docker compose run --rm` from cron. The whole repo root is bind-mounted, and AWS credentials are passed through environment variables. MLflow and Postgres run as normal services using named volumes.

---

## End-to-End Workflow

1. **Predict and log (VM2, inside the API container).** `/classify` returns predictions plus a `request_id` per record. After responding, a background task appends one JSON line per prediction to `active.jsonl`. The file is opened and closed on every write so rotation works.
2. **Receive answers (VM2).** `/ground-truth` (protected by an API key) appends each answer, keyed by `request_id`, to a separate `active_labels.jsonl`. Answers can arrive hours or days later and in any order.
3. **Rotate (VM2 host cron, hourly).** Each non-empty active file is moved into `ready/` as `batch_<time>.jsonl` or `labels_<time>.jsonl`. Files are first renamed to `.tmp`, then to `.jsonl` after a short pause, so VM1 never pulls a half-written file.
4. **Pull (VM1 host cron, every 30 min).** `rsync` pulls only completed `*.jsonl` files from VM2's `ready/` folder into `staging/` and removes them from VM2 after transfer. VM1 connects to VM2 over SSH; VM2 has no key to VM1.
5. **Join and version (VM1 host cron, triggers the DVC container).**
   1. Convert the new `.jsonl` files to dataframes.
   2. Join predictions and answers on `request_id`.
   3. Write only fully joined rows as a new immutable Parquet file in `data/joined/`.
   4. Keep unmatched predictions and answers in `data/pending/` until their counterpart arrives.
   5. Run `dvc add data/joined` and `dvc push` to upload to S3.
   6. Commit the updated `.dvc` pointer file to Git (local commit, no data in Git).

Joined rows are immutable: re-running is safe, and a later label for an already-joined `request_id` is ignored.

---

## Logged Schemas

**Prediction line (`batch_*.jsonl`):** `request_id`, `timestamp`, `model_name`, `model_version`, `schema_version`, `features`, `prediction`, `latency_ms`.

**Answer line (`labels_*.jsonl`):** `request_id`, `received_at`, `actual`.

**Joined Parquet:** one row per prediction with its `actual` outcome and `label_received_at`.

---

## Scheduling and Setup
* All scheduling is on the host OS via cron (no cron inside containers).
* VM2: `vm2_setup.sh` creates the data folders, writes the rotation script, and installs the hourly rotation job.
* VM1: `dvc_setup.sh` links VM1 to VM2 over SSH and installs the pull and ingest jobs. Docker is started separately.
* Jobs use `flock` so runs never overlap, and write to log files.

---

## Security Notes
* VM2 holds no AWS credentials and no SSH access to VM1.
* VM2 SSH is allowed from VM1's IP only.
* `/ground-truth` requires an API key, since bad labels would end up in training data.

---

## Known Limits
* `data/pending/` exists only on VM1's disk and is not backed up, so unmatched rows are lost if it is deleted.
* Predictions that never receive an answer stay pending indefinitely, unless an expiry rule is added.
* Probabilities are not stored per request, only in Prometheus metrics.

---

## Alternatives Considered

* **SQLite (WAL mode) on VM2:** An alternative to `.jsonl` if many writers risk interleaving lines.
* **Direct Parquet on VM2:** Avoided because Parquet is inefficient for single-request appends; conversion is deferred to VM1.
* **Direct S3 upload from VM2:** Avoided to keep AWS credentials off the public-facing server and keep network issues away from API health.
* **Joining on VM2:** Avoided because answers arrive late and out of order, and VM1 holds the versioned history and can re-run the join.
* **Message queue (Kafka / RabbitMQ / Redis Streams):** Better for high-throughput multi-node clusters, but too much overhead for a 2-VM setup.
* **Push from VM2 to VM1:** Viable, but a pull from VM1 is preferred so VM2 needs no SSH keys to VM1.
* **Cron inside containers:** Avoided; host cron is simpler and keeps SSH and cron daemons out of application containers.