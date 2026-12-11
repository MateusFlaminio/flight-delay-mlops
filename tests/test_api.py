"""API related tests."""

import json
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import serving.app as serving_app
from serving.app import app
from serving.schemas import BatchInferenceRequest

client = TestClient(app)


@pytest.fixture(autouse=True)
def request_log_dir(tmp_path, monkeypatch):
    """Keep request logs out of the repo; tests read them from here."""
    monkeypatch.setenv("REQUEST_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCE_LOG_DIR", str(tmp_path))
    return tmp_path


def read_logged_lines(directory) -> list[dict]:
    lines = []
    for path in sorted(directory.glob("requests-*.jsonl")):
        lines += [json.loads(line) for line in path.read_text().splitlines()]
    return lines


def test_health_check_with_model_is_healthy() -> None:
    app.state.model, app.state.model_version = object(), "7"
    try:
        response = client.get("/health")
    finally:
        app.state.model, app.state.model_version = None, None
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_version"] == "7"


def test_health_check_without_model_returns_503() -> None:
    app.state.model = None
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


def test_metrics_exposes_readiness_and_prediction_modes() -> None:
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "flight_delay_model_ready" in response.text
    for mode in ("live", "sandbox"):
        assert re.search(
            rf'^flight_delay_predictions_total\{{[^}}]*mode="{mode}"[^}}]*\}}',
            response.text,
            re.MULTILINE,
        )


def test_load_model_loads_resolved_version_once(monkeypatch) -> None:
    model = object()
    load_model = Mock(return_value=model)
    run_metrics = {
        "test_pred_share_on_time": 0.75,
        "test_pred_share_moderate_delay": 0.2,
        "test_pred_share_severe_delay": 0.05,
        "test_f1_macro": 0.48,
    }
    client = SimpleNamespace(
        get_model_version_by_alias=lambda name, alias: SimpleNamespace(
            version="7", run_id="run-1"
        ),
        get_run=lambda run_id: SimpleNamespace(
            data=SimpleNamespace(metrics=run_metrics)
        ),
    )
    monkeypatch.setattr(
        serving_app,
        "mlflow",
        SimpleNamespace(
            set_tracking_uri=Mock(),
            MlflowClient=lambda: client,
            pyfunc=SimpleNamespace(load_model=load_model),
        ),
    )

    loaded_model, version = serving_app.load_model()

    assert loaded_model is model
    assert version == "7"
    load_model.assert_called_once_with("models:/flight_delay_model/7")
    try:
        shares = {
            sample.labels["predicted_class"]: sample.value
            for metric in serving_app.PREDICTION_REFERENCE_SHARE.collect()
            for sample in metric.samples
        }
        assert {
            label: shares[label]
            for label in ("on_time", "moderate_delay", "severe_delay")
        } == {
            "on_time": 0.75,
            "moderate_delay": 0.2,
            "severe_delay": 0.05,
        }
        reference_f1 = {
            sample.labels["model_version"]: sample.value
            for metric in serving_app.MODEL_REFERENCE_F1.collect()
            for sample in metric.samples
        }
        assert reference_f1 == {"7": 0.48}
        assert model_info() == {"7": 1.0}
    finally:
        for label in ("on_time", "moderate_delay", "severe_delay"):
            serving_app.PREDICTION_REFERENCE_SHARE.remove(label)
        serving_app.MODEL_REFERENCE_F1.clear()
        serving_app.MODEL_INFO.clear()


def model_info() -> dict[str, float]:
    return {
        sample.labels["model_version"]: sample.value
        for metric in serving_app.MODEL_INFO.collect()
        for sample in metric.samples
    }


def test_model_info_is_set_without_a_reference_f1(monkeypatch) -> None:
    # the alerts' serving-version filter must not depend on test_f1_macro existing
    client = SimpleNamespace(
        get_model_version_by_alias=lambda name, alias: SimpleNamespace(
            version="9", run_id=None
        ),
    )
    monkeypatch.setattr(
        serving_app,
        "mlflow",
        SimpleNamespace(
            set_tracking_uri=Mock(),
            MlflowClient=lambda: client,
            pyfunc=SimpleNamespace(load_model=Mock(return_value=object())),
        ),
    )

    try:
        serving_app.load_model()
        assert model_info() == {"9": 1.0}
    finally:
        serving_app.MODEL_INFO.clear()


def test_model_ready_resets_after_lifespan_shutdown(monkeypatch) -> None:
    monkeypatch.setattr("serving.app.load_model", lambda: (object(), "7"))
    monkeypatch.setattr(app.state, "model", None, raising=False)
    monkeypatch.setattr(app.state, "model_version", None, raising=False)

    with TestClient(app) as lifespan_client:
        assert re.search(
            r"^flight_delay_model_ready\s+1(?:\.0)?$",
            lifespan_client.get("/metrics").text,
            re.MULTILINE,
        )

    assert re.search(
        r"^flight_delay_model_ready\s+0(?:\.0)?$",
        client.get("/metrics").text,
        re.MULTILINE,
    )


def valid_flight_record() -> dict[str, object]:
    return {
        "DAY_OF_WEEK": 1,
        "FL_DATE": "2024-01-15",
        "OP_UNIQUE_CARRIER": "AA",
        "ORIGIN": "JFK",
        "ORIGIN_CITY_NAME": "New York, NY",
        "DEST": "LAX",
        "DEST_CITY_NAME": "Los Angeles, CA",
        "CRS_DEP_TIME": 800,
        "CRS_ARR_TIME": 1100,
        "DISTANCE": 2475.0,
    }


def test_valid_payload_parses_into_batch_inference_request() -> None:
    payload = {
        "request_id": "test-request",
        "mode": "sandbox",
        "instances": [valid_flight_record()],
    }
    payload["instances"][0]["EXTRA_FIELD"] = "This field should be ignored"

    request = BatchInferenceRequest.model_validate(payload)

    assert isinstance(request, BatchInferenceRequest)
    assert request.instances[0].ORIGIN == "JFK"
    assert request.instances[0].CRS_DEP_TIME == 800


def test_missing_origin_raises_validation_error() -> None:
    flight_record = valid_flight_record()
    del flight_record["ORIGIN"]

    with pytest.raises(ValidationError):
        BatchInferenceRequest.model_validate(
            {
                "request_id": "test-request",
                "mode": "sandbox",
                "instances": [flight_record],
            }
        )


def test_string_crs_departure_time_raises_validation_error() -> None:
    flight_record = valid_flight_record()
    flight_record["CRS_DEP_TIME"] = "not-a-time"

    with pytest.raises(ValidationError):
        BatchInferenceRequest.model_validate(
            {
                "request_id": "test-request",
                "mode": "sandbox",
                "instances": [flight_record],
            }
        )


class FakeModel:
    """Stands in for the MLflow pyfunc model; returns one class per row."""

    def __init__(self, outputs: list[object]) -> None:
        self.outputs = outputs

    def predict(self, frame):
        return self.outputs[: len(frame)]


def post_classify(model: object, payload: dict[str, object]):
    app.state.model = model
    try:
        return client.post("/classify", json=payload)
    finally:
        app.state.model = None


def test_labels_accepts_valid_payload(request_log_dir) -> None:
    payload = {
        "request_id": "labels-request",
        "labels": ["on_time", "severe_delay"],
        "outcomes": [{"flight_id": "flight-1"}],
    }

    response = client.post("/labels", json=payload)

    assert response.status_code == 200
    assert response.json() == {"status": "received", "accepted": 2}
    lines = [
        json.loads(line)
        for line in (request_log_dir / "active_labels.jsonl").read_text().splitlines()
    ]
    assert lines[0]["request_id"] == "labels-request"
    assert lines[0]["labels"] == payload["labels"]
    assert lines[0]["outcomes"] == payload["outcomes"]


@pytest.mark.parametrize("mode", ["sandbox", "live"])
def test_labels_log_mode_tag(request_log_dir, mode: str) -> None:
    response = client.post(
        "/labels",
        json={
            "request_id": "labels-request",
            "mode": mode,
            "labels": ["moderate_delay"],
        },
    )

    lines = [
        json.loads(line)
        for line in (request_log_dir / "active_labels.jsonl").read_text().splitlines()
    ]
    assert response.status_code == 200
    assert lines[0]["mode"] == mode


def test_labels_are_also_logged_next_to_the_request_logs(request_log_dir) -> None:
    client.post(
        "/labels",
        json={
            "request_id": "labels-request",
            "mode": "live",
            "labels": ["on_time", "severe_delay"],
            "outcomes": [{"flight_id": "flight-1"}],
        },
    )

    (path,) = request_log_dir.glob("labels-*.jsonl")
    (line,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert line["request_id"] == "labels-request"
    assert line["mode"] == "live"
    assert line["labels"] == ["on_time", "severe_delay"]
    assert path.name == f"labels-{line['received_at'][:10]}.jsonl"
    assert "outcomes" not in line


def test_labels_copy_failure_does_not_fail_the_request(
    request_log_dir, monkeypatch
) -> None:
    blocker = request_log_dir / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("REQUEST_LOG_DIR", str(blocker))

    response = client.post(
        "/labels", json={"request_id": "labels-request", "labels": ["on_time"]}
    )

    assert response.status_code == 200
    assert (request_log_dir / "active_labels.jsonl").exists()


def test_labels_write_failure_returns_500(request_log_dir, monkeypatch) -> None:
    blocker = request_log_dir / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("INFERENCE_LOG_DIR", str(blocker))

    response = client.post(
        "/labels",
        json={"request_id": "labels-request", "labels": ["on_time"]},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to persist labels"


def test_classify_returns_labels_in_input_order() -> None:
    payload = {
        "request_id": "classify-request",
        "instances": [valid_flight_record() for _ in range(3)],
    }

    response = post_classify(FakeModel([3, 1, 2]), payload)

    assert response.status_code == 200
    assert response.json() == {
        "classifications": ["severe_delay", "on_time", "moderate_delay"]
    }


def test_classify_accepts_string_labels_from_model() -> None:
    payload = {"request_id": "classify-request", "instances": [valid_flight_record()]}

    response = post_classify(FakeModel(["moderate_delay"]), payload)

    assert response.json() == {"classifications": ["moderate_delay"]}


def test_classify_empty_batch_returns_empty_list() -> None:
    response = post_classify(
        FakeModel([]), {"request_id": "classify-request", "instances": []}
    )

    assert response.status_code == 200
    assert response.json() == {"classifications": []}


def test_classify_malformed_payload_returns_422() -> None:
    record = valid_flight_record()
    del record["ORIGIN"]

    response = post_classify(
        FakeModel([1]), {"request_id": "classify-request", "instances": [record]}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [("FL_DATE", "bad-date"), ("CRS_DEP_TIME", 1275)],
)
def test_classify_invalid_flight_fields_return_422(field: str, value: object) -> None:
    record = valid_flight_record()
    record[field] = value

    response = post_classify(
        FakeModel([1]), {"request_id": "classify-request", "instances": [record]}
    )

    assert response.status_code == 422


def test_classify_bad_date_in_batch_names_the_instance() -> None:
    good, bad = valid_flight_record(), valid_flight_record()
    bad["FL_DATE"] = "2024-02-30"
    bts = {**valid_flight_record(), "FL_DATE": "1/15/2024 12:00:00 AM"}

    response = post_classify(
        FakeModel([1, 1, 1]),
        {"request_id": "classify-request", "instances": [good, bts, bad]},
    )

    assert response.status_code == 422
    assert "index 2" in response.json()["detail"][0]["msg"]


def test_classify_accepts_iso_and_bts_dates_in_one_batch() -> None:
    bts = {**valid_flight_record(), "FL_DATE": "1/15/2024 12:00:00 AM"}

    response = post_classify(
        FakeModel([1, 1]),
        {"request_id": "classify-request", "instances": [valid_flight_record(), bts]},
    )

    assert response.status_code == 200


def test_classify_without_model_returns_503() -> None:
    response = post_classify(
        None, {"request_id": "classify-request", "instances": [valid_flight_record()]}
    )

    assert response.status_code == 503


def test_classify_unexpected_model_output_returns_500() -> None:
    response = post_classify(
        FakeModel([42]),
        {"request_id": "classify-request", "instances": [valid_flight_record()]},
    )

    assert response.status_code == 500


def test_classify_logs_one_line_per_flight(request_log_dir) -> None:
    payload = {
        "request_id": "classify-request",
        "mode": "sandbox",
        "instances": [valid_flight_record() for _ in range(2)],
    }

    response = post_classify(FakeModel([3, 1]), payload)

    lines = read_logged_lines(request_log_dir)
    assert response.status_code == 200
    assert [line["prediction"] for line in lines] == ["severe_delay", "on_time"]
    assert [line["row_index"] for line in lines] == [0, 1]
    assert {line["request_id"] for line in lines} == {response.headers["X-Request-ID"]}
    assert {line["mode"] for line in lines} == {"sandbox"}
    assert lines[0]["ORIGIN"] == "JFK"


def test_classify_still_answers_when_logging_fails(
    request_log_dir, monkeypatch
) -> None:
    # A file where the log directory should be makes every write fail
    blocker = request_log_dir / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("REQUEST_LOG_DIR", str(blocker))

    response = post_classify(
        FakeModel([1]),
        {"request_id": "classify-request", "instances": [valid_flight_record()]},
    )

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


@pytest.mark.parametrize("model", [None, FakeModel([42])])
def test_failed_classify_writes_no_log(request_log_dir, model) -> None:
    post_classify(
        model, {"request_id": "classify-request", "instances": [valid_flight_record()]}
    )

    assert read_logged_lines(request_log_dir) == []
