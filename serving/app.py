import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from prometheus_client import Counter, Gauge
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
    ["predicted_class", "mode"],
)
for _label in VALID_LABELS:
    for _mode in ("live", "sandbox"):
        PREDICTION_COUNTER.labels(predicted_class=_label, mode=_mode)

PREDICTION_REFERENCE_SHARE = Gauge(
    "flight_delay_prediction_reference_share",
    "Reference predicted class share from the loaded model's MLflow evaluation run",
    ["predicted_class"],
)

MODEL_REFERENCE_F1 = Gauge(
    "flight_delay_model_reference_f1_macro",
    "Hold-out test macro-F1 of the loaded model's training run (alerting reference)",
    ["model_version"],
)

MODEL_INFO = Gauge(
    "flight_delay_model_info",
    "Model version the API serves (always 1); alerts only act on rounds for it",
    ["model_version"],
)

MODEL_READY = Gauge(
    "flight_delay_model_ready",
    "Whether the ML model is loaded and ready for inference (1=ready, 0=not ready)",
)

MODEL_READY.set(0)
DEFAULT_INFERENCE_LOG_DIR = "/app/data/inference"
_log_lock = threading.Lock()


def _inference_log_path(filename: str) -> Path:
    return Path(os.getenv("INFERENCE_LOG_DIR") or DEFAULT_INFERENCE_LOG_DIR) / filename


def log_inference(
    records: list[dict[str, Any]],
    filename: str = "active.jsonl",
    *,
    raise_on_error: bool = False,
) -> None:
    """Append JSON lines (open/append/close per call for VM2 cron rotation)."""
    try:
        path = _inference_log_path(filename)
        payload = "".join(
            json.dumps(r, separators=(",", ":"), default=str) + "\n" for r in records
        )
        with _log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(payload)
    except Exception:
        logger.exception("Failed to write %s", filename)
        if raise_on_error:
            raise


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
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(name, alias)
    uri = f"models:/{name}/{mv.version}"
    logger.info("Loading model %s (%s@%s)", uri, name, alias)
    model = mlflow.pyfunc.load_model(uri)

    # Populate reference predicted-class shares from the model's training run
    run_metrics = client.get_run(mv.run_id).data.metrics if mv.run_id else {}
    shares = {
        label: float(run_metrics[f"test_pred_share_{label}"])
        for label in VALID_LABELS
        if f"test_pred_share_{label}" in run_metrics
    }
    if len(shares) == len(VALID_LABELS) and sum(shares.values()) > 0:
        total = sum(shares.values())
        for label, value in shares.items():
            PREDICTION_REFERENCE_SHARE.labels(predicted_class=label).set(value / total)
    MODEL_INFO.labels(model_version=str(mv.version)).set(1)
    if "test_f1_macro" in run_metrics:
        MODEL_REFERENCE_F1.labels(model_version=str(mv.version)).set(
            float(run_metrics["test_f1_macro"])
        )
    return model, str(mv.version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_version = None

    MODEL_READY.set(0)

    try:
        app.state.model, app.state.model_version = load_model()
        MODEL_READY.set(1)
        logger.info("Model loaded")
    except Exception:
        MODEL_READY.set(0)
        # Keep the service up so /health can report the problem; /classify returns 503.
        logger.exception("Could not load model from MLflow")
    try:
        yield
    finally:
        MODEL_READY.set(0)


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
def receive_labels(request: GroundTruthRequest) -> dict[str, Any]:
    """Persist ground-truth labels and post-flight outcomes; raise 500 on write failure so leaderboard retries.

    The batch log (active_labels.jsonl, pulled by VM1) is authoritative. A copy of the
    labels also goes next to the request logs for the evaluation rounds; that write
    never fails the request.
    """
    received_at = datetime.now(UTC)
    try:
        log_inference(
            [
                {
                    "request_id": request.request_id,
                    "mode": request.mode,
                    "received_at": received_at.isoformat(),
                    "labels": request.labels,
                    "outcomes": request.outcomes,
                }
            ],
            filename="active_labels.jsonl",
            raise_on_error=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to persist labels") from exc

    request_log.log_labels(
        request_id=request.request_id,
        received_at=received_at,
        mode=request.mode,
        labels=list(request.labels),
    )
    return {"status": "received", "accepted": len(request.labels)}


@app.post("/classify", response_model=BatchInferenceResponse)
def classify(
    request: BatchInferenceRequest,
    response: Response,
    background_tasks: BackgroundTasks,
) -> BatchInferenceResponse:
    """Classify a batch of flights; output order matches input order."""
    response.headers["X-Request-ID"] = request.request_id
    if not request.instances:
        return BatchInferenceResponse(classifications=[])

    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    records = [record.model_dump() for record in request.instances]
    frame = pd.DataFrame(records)
    try:
        predictions = model.predict(frame)
        predicted_labels = [to_label(p) for p in predictions]

        for label in predicted_labels:
            PREDICTION_COUNTER.labels(predicted_class=label, mode=request.mode).inc()
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc

    now = datetime.now(UTC)
    background_tasks.add_task(
        log_inference,
        [
            {
                "request_id": request.request_id,
                "timestamp": now.isoformat(),
                "model_name": model_name_and_alias()[0],
                "model_version": getattr(app.state, "model_version", None),
                "mode": request.mode,
                "instances": [i.model_dump(mode="json") for i in request.instances],
                "predictions": predicted_labels,
            }
        ],
    )

    request_log.log_batch(
        request_id=request.request_id,
        received_at=now,
        model_uri=model_uri(),
        model_version=getattr(app.state, "model_version", None),
        mode=request.mode,
        records=records,
        predictions=predicted_labels,
    )

    return BatchInferenceResponse(classifications=predicted_labels)
