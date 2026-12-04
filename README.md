# Flight Delay MLOps Pipeline

Group 10
- Daniel Nunes
- José Moura
- Mateus Flamínio
- Ulisses Rodrigues

### Prerequisites
- uv (targeting Python 3.14)
- Docker

### Install Dependencies
Install all project and development dependencies into a virtual environment:
```bash
uv sync
```

To sync without development dependencies:
```bash
uv sync --no-dev
```

Install the Git hooks after syncing dependencies:
```bash
uv run pre-commit install
```

The hooks format staged Python files with Ruff and apply safe Ruff lint fixes before each commit. To run them manually:
```bash
uv run pre-commit run --all-files
```

### Run Commands
- **Linting and code quality:**
  ```bash
  uv run ruff check .
  ```
- **Running tests:**
  ```bash
  uv run pytest
  ```
- **Start inference API:**
  ```bash
  uv run uvicorn serving.app:app --reload --host 0.0.0.0 --port 8000
  ```
- **Jupyter Notebook Kernel:**
  ```bash
  uv run ipython kernel install --user --name=flight-delay-mlops
  ```

### Data & Features
1. **Get the clean dataset** (tracked by DVC, made by the `preprocess` stage):
   ```bash
   dvc pull   # -> data/processed/flights_clean.parquet
   ```
2. **Build features** (all-numeric, no leakage columns). `FL_DATE` may be ISO (`2022-01-03`) or raw BTS (`1/3/2022 12:00:00 AM`) ->> invalid dates raise an error.
   ```bash
   uv run dvc repro            # both stages: raw csv -> flights_clean.parquet -> features
   # or only this step: 
   uv run python src/features/build_features.py

   # -> data/processed/features.parquet        features + FL_DATE + ARR_DELAY_CLASS
   # -> data/processed/feature_builder.joblib  fitted FlightFeatures (reuse for new flights on inference)
   ```

`FlightFeatures` (in `src/features/build_features.py`) is a scikit-learn transformer, so it can be the first step of the model pipeline:
```python
Pipeline([("features", FlightFeatures()), ("model", SomeClassifier())])
```
**Chronological splits** (`src/data/split.py`): split the *clean flights* by calendar month, never shuffled, and keep `FlightFeatures` inside the pipeline so it is fit on the training part only:
```python
from src.data.split import MonthlySplit, holdout_split

train, test = holdout_split(flights, test_months=1)  # last month = final test
cv = MonthlySplit(n_splits=3)  # train Jan-Feb|val Mar, Jan-Mar|Apr, Jan-Apr|May
cross_val_score(pipeline, train, train["ARR_DELAY_CLASS"], cv=cv, scoring="f1_macro")
```
`uv run python src/data/split.py` prints the months and row counts of each split.

### Feature drift detection

Compare an incoming CSV or Parquet batch, a single JSONL file, or a directory
containing `requests-*.jsonl` files with the 2022-2023 reference data using PSI
and Jensen-Shannon divergence for categorical features and a two-sample KS test
for numeric features:

```bash
uv run python -m src.monitoring.drift_detection \
  --current data/monitoring/recent_traffic.parquet
```

For a directory of JSONL request logs, pass the directory as `--current`:

```bash
uv run python -m src.monitoring.drift_detection \
  --current data/monitoring/request_logs/
```

Only files matching `requests-*.jsonl` in that directory are read.

The command prints one result per test and feature. PSI values at least `0.2`,
Jensen-Shannon divergence values at least `0.1`, and KS p-values below `0.05`
are marked as drifted. JS divergence is symmetric and bounded between 0 and 1,
which complements PSI's sensitivity to relative category changes. Use
`--psi-top-k` to change the default 25 reference categories retained for PSI;
all other categories are grouped into `OTHER`. Use
`--output path/to/results.csv` to save the report, or pass `--categorical` and
`--numerical` to select columns.

Notebooks: `01_eda_and_features.ipynb` (raw EDA), `02_features_visualization.ipynb` (features vs delay class).

### DVC Quick Guide

To set up DVC locally, run the following commands. This generates a `.dvc/config.local` file containing your local credentials, which should not be committed to Git:

```bash
dvc remote modify --local r2_remote access_key_id ACCESS_KEY_ID
dvc remote modify --local r2_remote secret_access_key SECRET_ACCESS_KEY
```

* **Pull the dataset:**
```bash
dvc pull
```

* **Push a new dataset version:**
```bash
dvc push
```

* **Run the pipeline:**
```bash
dvc repro
```


* **Modify the pipeline:** Update the definitions directly in `dvc.yaml`.
* **Version control:** Always commit changes to `.dvc/config`, `dvc.yaml`, and `dvc.lock` to Git.


### VM1: MLflow Tracking
VM1 hosts the MLflow tracking server, Model Registry, PostgreSQL database, and MLflow artifacts.

How to configure and start the services:

```bash
cd infrastructure/vm1_tracking
cp .env.example .env
# Edit .env and set a strong POSTGRES_PASSWORD.
docker compose up -d --build
# To start-up the dvc worker do
docker compose --profile jobs build dvc-worker
```

The `POSTGRES_DB` value must be the same database name used by both services. Check the deployment with:

```bash
docker ps
curl http://localhost:5000/version
```

MLflow is available at `http://<VM1_IP>:5000`. Configure training jobs and VM2 with:

```bash
MLFLOW_TRACKING_URI=http://<VM1_IP>:5000
```

### VM2: Production and Monitoring

For manual deployments, configure the production stack environment variables before
starting Docker Compose:

```bash
cd infrastructure/vm2_production
cp .env.example .env
# Edit .env and set the VM1 address and a strong GF_SECURITY_ADMIN_PASSWORD.
docker compose up -d
```

The continuous deployment workflow provides these values directly through the
`GF_SECURITY_ADMIN_USER` repository variable and
`GF_SECURITY_ADMIN_PASSWORD` repository secret.


### VM1–VM2: Inference Data Collection and Transfer

The inference data pipeline transfers predictions and ground-truth labels from VM2 to VM1, joins them using `request_id`, and stores the resulting dataset in DVC.

**1. Configure SSH access from VM1 to VM2**

On VM1, generate an SSH key:

```bash
ssh-keygen -t ed25519
```

Copy the public key to VM2:

```bash
ssh-copy-id admin@<VM2_IP>
```

Test the connection:

```bash
ssh admin@<VM2_IP> hostname
```

**2. Configure inference log rotation on VM2**

The API stores incoming requests in:

- `serving/data/inference/active.jsonl`
- `serving/data/inference/active_labels.jsonl`

Rotate these files into the `ready/` directory:

```bash
bash ~/rotate_inference.sh
```

The rotation script generates timestamped prediction and label files.

Configure automatic rotation using cron:

```bash
crontab -e
```

Add:

```cron
0 0 * * * /bin/bash /home/admin/rotate_inference.sh >> /home/admin/rotate_inference.log 2>&1
```

**3. Configure automatic transfer on VM1**

VM1 retrieves completed batches from VM2 using `rsync`.

The transfer command is:

```bash
rsync -az --remove-source-files admin@<VM2_IP>:/home/admin/flight-delay-mlops/serving/data/inference/ready/ /home/admin/flight-delay-mlops/staging/
```

The VM1 cron configuration should schedule:
- Data transfer every 30 minutes.
- Data ingestion every 30 minutes, offset by 5 minutes.

Edit the schedule:

```bash
crontab -e
```

Example:

```cron
*/30 * * * * rsync -az --remove-source-files admin@<VM2_IP>:/home/admin/flight-delay-mlops/serving/data/inference/ready/ /home/admin/flight-delay-mlops/staging/ >> /home/admin/flight-delay-mlops/logs/transfer.log 2>&1

5,35 * * * * cd /home/admin/flight-delay-mlops && docker compose -f infrastructure/vm1_tracking/docker-compose.yml run --rm --entrypoint sh dvc-worker -c "sh infrastructure/vm1_tracking/scripts/ingest.sh" >> /home/admin/flight-delay-mlops/logs/ingest.log 2>&1
```

Check the installed schedule:

```bash
crontab -l
sudo systemctl status cron
```

**4. Data joining and DVC tracking**

VM1 executes `infrastructure/vm1_tracking/scripts/ingest.sh`, which runs `join_and_stage.py`.

The script:
- Matches predictions and labels using `request_id`.
- Checks consistency between predictions, instances, labels, and outcomes.
- Stores both `live` and `sandbox` matched records in `data/joined/`, preserving the `mode` column.
- Keeps unmatched records in `data/pending/`.
- Tracks `data/joined/` using DVC and pushes it to the configured remote.
- Commits updated DVC metadata to Git.

**5. Manual end-to-end test**

On VM2, rotate the inference logs:

```bash
bash ~/rotate_inference.sh
```

On VM1, transfer the files:

```bash
rsync -avz admin@<VM2_IP>:/home/admin/flight-delay-mlops/serving/data/inference/ready/ ~/flight-delay-mlops/staging/
```

Run ingestion:

```bash
cd ~/flight-delay-mlops

docker compose -f infrastructure/vm1_tracking/docker-compose.yml run --rm --entrypoint sh dvc-worker -c "sh infrastructure/vm1_tracking/scripts/ingest.sh"
```

Verify the joined dataset:

```bash
ls -lh data/joined/
```

The ingestion output reports the number of live, sandbox, mismatched, and pending records.

**Important:** Prediction and label requests must use the same `request_id`. Ensure VM1 has SSH access to VM2 and valid DVC credentials before enabling automatic transfer.