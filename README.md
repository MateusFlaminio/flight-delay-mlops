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
