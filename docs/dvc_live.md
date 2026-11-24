# Live Inference Data Tracking Pipeline (Dockerized 2-VM Setup)

## Architecture Overview
This pipeline captures live inference requests on **VM2** without adding latency to predictions, then pulls and versions the data on **VM1** using **DVC** (backed by S3). Both VMs run their services in Docker, while the host OS handles file rotation and `rsync` transfers.

* **VM2 (Inference & Prometheus — Docker):** Serves predictions and appends raw request data to a bind-mounted host directory. Holds no AWS/S3 credentials and no SSH write access to VM1.
* **VM1 (MLflow & DVC — Docker):** Pulls completed batches from VM2 onto the host, converts them to Parquet, and versions/uploads them to S3 via DVC.

---

## Docker Setup Requirements

### VM2 (Inference Container)
Bind-mount a host directory into the inference container so logs survive container restarts and remain accessible to the host `cron` and `rsync`:
```yaml
# docker-compose.yml (VM2)
services:
  inference-api:
    volumes:
      - /var/data/inference:/app/data/inference

```

* **Permissions:** Ensure the user inside the container and the VM2 host user (used by `cron` and `rsync`) both have read/write permissions on `/var/data/inference`.

### VM1 (DVC / Training Container)

Bind-mount the pulled staging folder and your project/DVC repo into the VM1 container (along with AWS credentials via env vars or `~/.aws`):

```yaml
# docker-compose.yml (VM1)
services:
  mlops-worker:
    volumes:
      - ./staging:/app/staging
      - ./repo:/app/repo

```

---

## End-to-End Workflow (Without VM2 Touching S3)

1. **Capture (VM2 — Inside Inference Container)**
* The inference endpoint returns the prediction immediately and uses a background task (e.g., FastAPI `BackgroundTasks`) to append one JSON object per line to `/app/data/inference/active.jsonl` (which writes directly to `/var/data/inference/active.jsonl` on the VM2 host).


2. **Rotate (VM2 — Host Cron)**
* On a schedule (e.g., hourly/daily), a cron job on the **VM2 host** atomically moves `active.jsonl` into a `ready/` folder so VM1 never pulls a file mid-write:
```bash
mv /var/data/inference/active.jsonl /var/data/inference/ready/batch_$(date +%Y%m%d_%H%M).jsonl

```




3. **Pull (VM1 — Host Cron)**
* A cron job on the **VM1 host** pulls only completed files from VM2's host directory and removes them upon verified transfer:
```bash
rsync -avz --remove-source-files vm2_user@vm2_ip:/var/data/inference/ready/*.jsonl ./staging/

```




4. **Convert & Version (VM1 — Inside DVC Container)**
* The same VM1 host cron job triggers the DVC container (e.g., via `docker compose exec -T mlops-worker ...`) to:
1. Convert the `.jsonl` files in `/app/staging/` into an immutable Parquet file inside `/app/repo/data/inference/batch_YYYYMMDD_HHMM.parquet`.
2. Run `dvc add data/inference && dvc push` to upload the new batch to S3.
3. Commit the updated `data/inference.dvc` file to Git.


* Inference batches remain separate from the training set until joined with ground-truth labels in a dedicated retraining pipeline.



---

## Logged Schema (`.jsonl`)

Each line represents one inference request (or one record in a batch request):

```json
{
  "request_id": "a1b2c3d4-...",
  "timestamp": "2026-11-24T17:30:00Z",
  "model_name": "flight_delay_model",
  "model_version": "3",
  "schema_version": "1.0",
  "features": { "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX" },
  "prediction": "on_time",
  "probabilities": { "on_time": 0.82, "moderate_delay": 0.14, "severe_delay": 0.04 },
  "latency_ms": 12.4
}

```

* **`request_id`:** Links predictions back to ground truth when actual outcomes arrive later.
* **`model_version` & `schema_version`:** Tracks which model produced the prediction and guards against feature drift.
* **`probabilities`:** Useful for detecting confidence drift before ground truth is available.

---

## Alternatives Considered

* **SQLite (WAL mode) on VM2:** A good alternative to `.jsonl` if multiple API workers write concurrently and risk interleaving file lines.
* **Direct Parquet on VM2:** Avoided because Parquet is columnar and inefficient for single-request appends; conversion is deferred to VM1.
* **Direct S3 Upload from VM2:** Avoided to keep AWS credentials off the public-facing inference server and prevent network issues from affecting API health.
* **Message Queue (Kafka / RabbitMQ / Redis Streams):** Better suited for high-throughput, multi-node clusters, but unnecessary operational overhead for a 2-VM setup.
* **Push from VM2 to VM1:** Viable via `rsync`, but a pull from VM1 is preferred so VM2 needs zero SSH keys to VM1.
* **Cron Inside Containers:** Avoided because running `cron` and `rsync` on the host OS is simpler and avoids bundling SSH/cron daemons into application containers.