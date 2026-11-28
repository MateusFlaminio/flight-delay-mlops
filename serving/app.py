import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator

from serving import request_log
from serving.schemas import (
    BatchInferenceRequest,
    BatchInferenceResponse,
    GroundTruthRequest,
)

logger = logging.getLogger("serving")

# Training labels
CLASS_LABELS = {1: "on_time", 2: "moderate_delay", 3: "severe_delay"}
VALID_LABELS = set(CLASS_LABELS.values())

# FIXME: Also defined in models/registry.py; should be a single source of truth.
DEFAULT_MODEL_NAME = "flight_delay_model"
DEFAULT_MODEL_ALIAS = "production"


# This counts predictions. The label allows Grafana to group by 'on_time', etc.
PREDICTION_COUNTER = Counter(
    "flight_delay_predictions_total",
    "Total number of predictions made by the model",
    ["predicted_class"],
)

INFERENCE_LOG_PATH = "/app/data/inference/active.jsonl"
LABELS_LOG_PATH = "/app/data/inference/active_labels.jsonl"


def log_inference(
    records: list[dict[str, Any]], path: str = INFERENCE_LOG_PATH
) -> None:
    """Append one JSON line per prediction. Never raises, so logging can't break the API."""
    try:
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        # Open, append, close on every call so the VM2 cron rotation works.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, payload.encode())
        finally:
            os.close(fd)
    except Exception:
        logger.exception("Failed to write inference log")


def model_name_and_alias() -> tuple[str, str]:
    """
    Return the model name and alias to use for MLflow. The model name is taken from the environment variable MLFLOW_MODEL_NAME, or defaults to DEFAULT_MODEL_NAME.
    The alias is taken from the environment variable MODEL_ALIAS, or defaults to DEFAULT_MODEL_ALIAS.
    """
    name = os.getenv("MLFLOW_MODEL_NAME") or DEFAULT_MODEL_NAME
    alias = os.getenv("MODEL_ALIAS") or DEFAULT_MODEL_ALIAS
    return name, alias


def model_uri() -> str:
    """
    Return the MLflow model URI for the model to use. The URI is of the form "models:/<model_name>@<alias>", where <model_name> and <alias> are obtained from model_name_and_alias().
    """
    name, alias = model_name_and_alias()
    return f"models:/{name}@{alias}"


def load_model() -> tuple[Any, str]:
    """
    pull model from Mlflow server
    Returns:
        model: the loaded model
        model_uri: the URI of the model
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    name, alias = model_name_and_alias()

    # Resolve the alias to a fixed version first, so /health reports
    # the same model that /classify will use, even if the alias is moved in between.
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    uri = f"models:/{name}/{version}"
    logger.info("Loading model %s (%s@%s)", uri, name, alias)
    return mlflow.pyfunc.load_model(uri), str(version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_version = None
    try:
        app.state.model, app.state.model_version = load_model()
        logger.info("Model loaded")
    except Exception:
        # Keep the service up so /health can report the problem; /classify returns 503.
        logger.exception("Could not load model from MLflow")
    yield


app = FastAPI(
    title="Flight Delay Prediction API",
    description="Batch inference and observability endpoint for flight delay classification",
    lifespan=lifespan,
)


# PROMETHEUS INSTRUMENTATION
# This automatically exposes the /metrics endpoint and tracks HTTP requests
Instrumentator().instrument(app).expose(app)


def to_label(prediction: Any) -> str:
    """Map a raw model output (int class 1-3 or already a label string) to a label."""
    if isinstance(prediction, str) and prediction in VALID_LABELS:
        return prediction
    try:
        return CLASS_LABELS[int(prediction)]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Unexpected model output: {prediction!r}") from exc


@app.get("/health")
def health_check(response: Response) -> dict[str, Any]:
    """
    Healthy if the model is loaded, 503 otherwise!
    Deploys checks must be able to check this (teach did talk about that, i forgot to write it down)
    """
    model_loaded = getattr(app.state, "model", None) is not None
    if not model_loaded:
        response.status_code = 503
    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded,
        "model_uri": model_uri(),
        "model_version": getattr(app.state, "model_version", None),
    }


@app.post("/labels", status_code=200)
def labels(
    request: GroundTruthRequest, background_tasks: BackgroundTasks
) -> dict[str, int]:
    """Receive actual outcomes; stored as-is, joined to predictions later on VM1."""
    background_tasks.add_task(
        log_inference,
        [
            {
                "request_id": request.request_id,
                "received_at": datetime.now(UTC).isoformat(),
                "actuals": request.actuals,
            }
        ],
        LABELS_LOG_PATH,
    )
    return {"accepted": len(request.actuals)}


@app.post("/classify", response_model=BatchInferenceResponse)
def classify(
    request: BatchInferenceRequest, background_tasks: BackgroundTasks
) -> BatchInferenceResponse:
    """Classify a batch of flights; output order matches input order."""
    if not request.instances:
        return BatchInferenceResponse(classifications=[])

    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    records = [record.model_dump() for record in request.instances]
    frame = pd.DataFrame(records)
    try:
        predictions = model.predict(frame)
        labels = [to_label(p) for p in predictions]

        # PROMETHEUS METRIC UPDATE
        # Increment the counter for each predicted class in the batch
        for label in labels:
            PREDICTION_COUNTER.labels(predicted_class=label).inc()
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc

    # Log after the response is sent
    background_tasks.add_task(
        log_inference,
        [
            {
                "request_id": request.request_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "model_name": model_name_and_alias()[0],
                "model_version": app.state.model_version,
                "mode": request.mode,
                "instances": [i.model_dump(mode="json") for i in request.instances],
                "predictions": labels,
            }
        ],
    )

    # Keep what we served so the delayed labels can be joined to it later
    request_log.log_batch(
        request_id=request.request_id,
        received_at=datetime.now(UTC),
        model_uri=model_uri(),
        model_version=getattr(app.state, "model_version", None),
        records=records,
        predictions=labels,
    )

    return BatchInferenceResponse(classifications=labels)
