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
