import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator

from serving.schemas import BatchInferenceRequest, BatchInferenceResponse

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


def model_uri() -> str:
    name = os.getenv("MLFLOW_MODEL_NAME") or DEFAULT_MODEL_NAME
    alias = os.getenv("MODEL_ALIAS") or DEFAULT_MODEL_ALIAS

    return f"models:/{name}@{alias}"


def load_model() -> Any:
    """Pull the model from the MLflow server."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    uri = model_uri()
    logger.info("Loading model %s", uri)

    return mlflow.pyfunc.load_model(uri)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        app.state.model = load_model()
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
def health_check() -> dict[str, str]:
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/classify", response_model=BatchInferenceResponse)
def classify(request: BatchInferenceRequest) -> BatchInferenceResponse:
    """Classify a batch of flights; output order matches input order."""
    if not request.instances:
        return BatchInferenceResponse(classifications=[])

    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    frame = pd.DataFrame([record.model_dump() for record in request.instances])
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

    return BatchInferenceResponse(classifications=labels)
