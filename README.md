# Flight Delay MLOps Pipeline

End-to-end MLOps system that predicts the **arrival delay severity** of US domestic
flights (BTS On-Time Performance data, 2022–2023) from information available before
scheduled departure. Each flight is classified as:

| Class            | Arrival delay      |
| ---------------- | ------------------ |
| `on_time`        | < 15 min           |
| `moderate_delay` | 15 – 59 min        |
| `severe_delay`   | ≥ 60 min           |

The project covers data versioning (DVC), experiment tracking and model registry
(MLflow), CI/CD with GitHub Actions and Docker, a FastAPI batch inference service,
and production monitoring with Prometheus/Grafana. See
[`docs/project_statement.md`](docs/project_statement.md) for the assignment and
[`docs/architecture.md`](docs/architecture.md) for how everything fits together.

**Group 10 - Pastel de Data**
- Daniel Nunes
- José Moura
- Mateus Flamínio
- Ulisses Rodrigues

---

## Repository layout

| Path | Contents |
| ---- | -------- |
| `src/data/` | `preprocess.py` (raw CSV → clean Parquet + label), `split.py` (chronological splits) |
| `src/features/` | `build_features.py` - `FlightFeatures` sklearn transformer |
| `src/models/` | `train.py` (training, quality gate, MLflow logging), `registry.py` (staging/production aliases) |
| `src/monitoring/` | `drift_detection.py` (PSI / JS / KS), `evaluation.py` (delayed-label scoring per round, overall and per airline/origin), `exporter.py` (publishes both to Prometheus) |
| `serving/` | FastAPI app (`app.py`), request schemas, per-flight request log, Dockerfile |
| `training/` | Training container (Dockerfile + entrypoint: `dvc pull` of what training reads → train; no `dvc repro` on VM1) |
| `infrastructure/vm1_tracking/` | MLflow + PostgreSQL compose stack, DVC worker, ingest/join scripts |
| `infrastructure/vm2_production/` | Serving API + Prometheus + Grafana compose stack, dashboards, setup script |
| `.github/workflows/` | CI → Delivery → Staging → Deployment pipelines |
| `notebooks/` | EDA and feature visualisation |
| `tests/` | pytest suite (runs with a temporary local MLflow, no VM needed) |
| `docs/` | Project statement, architecture, improvements backlog, API and data notes |

---

## Quickstart

**Prerequisites:** [uv](https://docs.astral.sh/uv/) (Python 3.14), Docker, DVC credentials for the R2 remote.

```bash
uv sync                          # project + dev dependencies (uv sync --no-dev for runtime only)
uv run pre-commit install        # Ruff format + lint on every commit
cp .env.example .env             # optional: MLFLOW_TRACKING_URI, experiment and model names
```

Configure DVC credentials once (written to the git-ignored `.dvc/config.local`):

```bash
uv run dvc remote modify --local r2_remote access_key_id <ACCESS_KEY_ID>
uv run dvc remote modify --local r2_remote secret_access_key <SECRET_ACCESS_KEY>
uv run dvc pull                  # data/raw/bts_22_23.csv + processed outputs
uv run dvc repro                 # preprocess -> build_features (only reruns what changed)
```

Register a Jupyter kernel for the notebooks:

```bash
uv run ipython kernel install --user --name=flight-delay-mlops
```

---

## Common commands

| Task | Command |
| ---- | ------- |
| Lint / format check (as CI) | `uv run ruff check . && uv run ruff format --check .` |
| Run all hooks | `uv run pre-commit run --all-files` |
| Tests | `uv run pytest` (single: `uv run pytest tests/test_api.py::test_name`) |
| Show chronological splits | `uv run python src/data/split.py` |
| Train, log and register | `uv run python -m src.models.train` |
| Quick training run | `uv run python -m src.models.train --sample-frac 0.05` |
| Train and mark `@staging` / `@production` | `... train --stage` / `... train --promote` |
| Promote or roll back a version | `uv run python -m src.models.registry <version>` |
| Promote the staging candidate | `uv run python -m src.models.registry --from-alias staging` |
| Serve locally | `uv run uvicorn serving.app:app --reload --host 0.0.0.0 --port 8000` |

Training reads `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME` and `MLFLOW_MODEL_NAME`
from the environment or `.env` (falls back to a local `./mlflow.db`). A model is only
registered if it passes the quality gate (macro-F1 ≥ `MIN_F1_MACRO`, default 0.33, and
every class ≥ 1 % of test predictions).

### Feature drift detection

Compares a batch (CSV, Parquet, a JSONL file, or a directory of `requests-*.jsonl[.gz]`
request logs, streamed with sandbox rows dropped) with the 2022–2023 reference data: PSI and Jensen-Shannon divergence
for categorical features, two-sample KS for numeric features.

```bash
uv run python -m src.monitoring.drift_detection --current data/monitoring/request_logs/
uv run python -m src.monitoring.drift_detection --current batch.parquet --output drift.json
uv run python -m src.monitoring.drift_detection --save-reference-sample reference.parquet
```

Defaults: PSI ≥ 0.2, JS ≥ 0.1, KS p < 0.05 **and** statistic ≥ 0.1 are flagged as
drift. Sandbox rows are excluded unless `--include-sandbox` is passed. Other flags:
`--categorical`, `--numerical`, `--psi-top-k` (default 25, rest grouped into `OTHER`),
`--reference`, `--window-days N` (only the last N days of a log directory), threshold overrides.
On VM2 the `monitoring-jobs` container runs it every 15 minutes.

### Delayed-label evaluation

Once a round's ground truth is released, score the predictions the API logged:

```bash
uv run python -m src.monitoring.evaluation --round-id 3 --labels labels_round3.parquet \
  --log-dir request_logs --output-metrics metrics.json --output-joined joined.parquet
```

Logs one MLflow run per serving model version to the `production_monitoring`
experiment (macro-F1, accuracy, per-class F1, confusion matrix, label coverage, and
per-airline / per-origin subgroups with at least `--min-subgroup-samples` flights).

The live labels posted to `POST /labels` are also written to `labels-<day>.jsonl` in
`REQUEST_LOG_DIR`. They are scored by matching each label to its prediction on
`(request_id, row_index)`:

```bash
uv run python -m src.monitoring.evaluation --live-labels request_logs --date 2026-12-09 \
  --log-dir request_logs --output-metrics rounds/round_2026-12-09.json
```

On VM2, `monitoring-jobs` runs this once for each finished day, for the serving model
version. A day missed at midnight is caught up later, oldest first (`EVAL_CATCHUP_DAYS`, default 7).

### Monitoring exporter

```bash
uv run python -m src.monitoring.exporter --metrics-dir data/monitoring --port 9101
```

Publishes `drift.json` and the newest `rounds/*.json` from `--metrics-dir` as the
Prometheus metrics used by Grafana dashboards 2 and 3. See `docs/architecture.md` §8
for the VM2 setup and the per-round procedure.

---

## Inference API

| Endpoint | Description |
| -------- | ----------- |
| `GET /health` | 200 when the model is loaded, 503 otherwise; reports model URI and version |
| `POST /classify` | Batch inference; returns one class per instance, in input order |
| `POST /labels` | Receives delayed ground-truth labels for a `request_id` |
| `GET /metrics` | Prometheus metrics |

```bash
curl -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d '{
  "request_id": "demo-1",
  "mode": "sandbox",
  "instances": [{
    "DAY_OF_WEEK": 1, "FL_DATE": "2024-01-15", "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK", "ORIGIN_CITY_NAME": "New York, NY",
    "DEST": "LAX", "DEST_CITY_NAME": "Los Angeles, CA",
    "CRS_DEP_TIME": 800, "CRS_ARR_TIME": 1100, "DISTANCE": 2475.0
  }]
}'
# {"classifications": ["on_time"]}
```

`mode` is `live` (default) or `sandbox`; sandbox traffic is excluded from monitoring.
Invalid payloads return 422. Request log format: [`docs/api_reference.md`](docs/api_reference.md).

---

## CI/CD

| Workflow | Trigger | Runner | What it does |
| -------- | ------- | ------ | ------------ |
| `1_continuous_integration.yml` | push / PR to `main`, `dev` | GitHub-hosted | Ruff, pytest, build + push `training` and `serving` images tagged `:<sha>` |
| `2_continuous_delivery.yml` | after 1 succeeds | `[self-hosted, VM1]` | Train in the training container, register, set `@staging`, smoke-test serving, push `serving:staging` |
| `3_continuous_staging.yml` | after 2 succeeds | `[self-hosted, VM1]` | Re-test serving with the staging model; **on `main` only** promote `@staging` → `@production` |
| `4_continuous_deployment.yml` | after 3 succeeds on `main` | `[self-hosted, VM2]` | Tag `serving:production`, redeploy `serving-api` and the monitoring stack on VM2, health + inference checks |
| `5_continuous_training.yml` | manual, or a drift / degradation alert (`workflow_dispatch` on `main`) | `[self-hosted, VM1]` | Retrain in the training container, compare the new version with `@production`, smoke-test it in the serving image, promote it only if it wins and serves (`main` only), then dispatch workflow 4 |

Pushes to `dev` are fully tested but never change production. Required repository
configuration:

- **Variables:** `REGISTRY`, `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME`, `GF_SECURITY_ADMIN_USER`
- **Variable for the API's batch logs on VM2:** `INFERENCE_DATA_DIR`, an absolute path (currently `/home/admin/flight-delay-mlops/serving/data/inference`). Workflow 4 refuses to deploy without it (see `docs/dvc_live.md`).
- **Variable for live training data:** `VM1_REPO_DIR`, the absolute path of VM1's own clone, where the ingest cron commits `data/joined.dvc`. Without it, workflows 2 and 5 train on the 2022–23 data only and print a warning (see `docs/dvc_live.md`).
- **Secrets:** `DVC_ACCESS_KEY_ID`, `DVC_SECRET_ACCESS_KEY`, `GF_SECURITY_ADMIN_PASSWORD`
- **Optional secret (alert-triggered retraining):** `RETRAIN_DISPATCH_TOKEN`, a fine-grained token for this repository with *Actions: read and write*. Workflow 4 passes it to `alert-webhook-logger` on VM2; without it, the trigger is off (see `docs/architecture.md` §6).

---

## Deployment

### VM1 - MLflow tracking and data versioning

```bash
cd infrastructure/vm1_tracking
cp .env.example .env              # set a strong POSTGRES_PASSWORD and the DVC keys
docker compose up -d --build      # postgres + mlflow on host port ${MLFLOW_PORT:-5000} (5001 on VM1)
docker compose --profile jobs build dvc-worker
curl http://localhost:5001/version
```

Clients use `MLFLOW_TRACKING_URI=http://<VM1_IP>:<MLFLOW_PORT>` (currently `http://10.17.0.164:5001`). To pull inference logs from VM2
and version joined data with DVC, run `bash scripts/dvc_setup.sh <vm2_user> <vm2_ip> <vm2_ready_dir>`
(sets up SSH and the cron jobs; see [`docs/dvc_live.md`](docs/dvc_live.md)).

### VM2 - Production serving and monitoring

```bash
cd infrastructure/vm2_production
cp .env.example .env              # VM1 address, image repository, Grafana admin password
docker compose up -d
bash scripts/vm2_setup.sh         # one-time: inference log folder + rotation cron
```

Workflow 4 redeploys the whole stack from the runner's checkout:
- the containers: API, `monitoring-jobs`, exporter, alert webhook, Alertmanager, Prometheus and Grafana;
- with the env taken from the repository variables and secrets (VM2's `.env` is only for manual runs).

Ports: API `8080`, Prometheus `9090`, Alertmanager `9093`, Grafana `3000` (dashboards are provisioned from
`grafana/provisioning/`).

**One-time after the first deploy:** copy the drift reference sample into the `monitoring_data` volume
(`docs/architecture.md` §8). Hosts, crons, checks and manual steps are in
[`docs/operations.md`](docs/operations.md).

---

## Documentation

- [Project statement](docs/project_statement.md) - assignment and grading
- [Architecture](docs/architecture.md) - components, data flow, CI/CD, monitoring
- [Operations runbook](docs/operations.md) - VMs, crons, checks, manual steps, disk, incident log
- [Improvements backlog](docs/improvements.md) - known gaps, bugs and next steps
- [API reference](docs/api_reference.md) - request log format
- [Live inference data tracking](docs/dvc_live.md) - VM2 → VM1 log ingestion with DVC
- [Dataset versioning](docs/dataset_versioning.md) - raw and processed dataset notes
- [Work plan](docs/work_plan/) - weekly team plan
