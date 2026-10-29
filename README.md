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
