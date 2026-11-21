import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from mlflow import MlflowClient

from serving import request_log
from serving.schemas import BatchInferenceRequest, BatchInferenceResponse

logger = logging.getLogger("serving")

# Training labels
CLASS_LABELS = {1: "on_time", 2: "moderate_delay", 3: "severe_delay"}
VALID_LABELS = set(CLASS_LABELS.values())

# FIXME: Also defined in models/registry.py; should be a single source of truth.
DEFAULT_MODEL_NAME = "flight_delay_model"
DEFAULT_MODEL_ALIAS = "production"


def model_name_and_alias() -> tuple[str, str]:
    name = os.getenv("MLFLOW_MODEL_NAME") or DEFAULT_MODEL_NAME
    alias = os.getenv("MODEL_ALIAS") or DEFAULT_MODEL_ALIAS

    return name, alias


def model_uri() -> str:
    name, alias = model_name_and_alias()

    return f"models:/{name}@{alias}"


def load_model_version() -> str | None:
    """Which MLflow version the alias points to (recorded in the request log)."""
    name, alias = model_name_and_alias()
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except Exception:
        logger.exception("Could not resolve model version")
        return None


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
    app.state.model_version = None
    try:
        app.state.model = load_model()
        app.state.model_version = load_model_version()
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
def classify(
    request: BatchInferenceRequest, response: Response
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
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc

    # Keep what we served so the delayed labels can be joined to it later
    request_id = str(uuid.uuid4())
    request_log.log_batch(
        request_id=request_id,
        received_at=datetime.now(UTC),
        model_uri=model_uri(),
        model_version=getattr(app.state, "model_version", None),
        records=records,
        predictions=labels,
    )
    response.headers["X-Request-ID"] = request_id

    return BatchInferenceResponse(classifications=labels)
