"""API related tests."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from serving.app import app
from serving.schemas import BatchInferenceRequest

client = TestClient(app)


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
    payload = {"instances": [valid_flight_record()]}
    payload["instances"][0]["EXTRA_FIELD"] = "This field should be ignored"

    request = BatchInferenceRequest.model_validate(payload)

    assert isinstance(request, BatchInferenceRequest)
    assert request.instances[0].ORIGIN == "JFK"
    assert request.instances[0].CRS_DEP_TIME == 800


def test_missing_origin_raises_validation_error() -> None:
    flight_record = valid_flight_record()
    del flight_record["ORIGIN"]

    with pytest.raises(ValidationError):
        BatchInferenceRequest.model_validate({"instances": [flight_record]})


def test_string_crs_departure_time_raises_validation_error() -> None:
    flight_record = valid_flight_record()
    flight_record["CRS_DEP_TIME"] = "not-a-time"

    with pytest.raises(ValidationError):
        BatchInferenceRequest.model_validate({"instances": [flight_record]})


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


def test_classify_returns_labels_in_input_order() -> None:
    payload = {"instances": [valid_flight_record() for _ in range(3)]}

    response = post_classify(FakeModel([3, 1, 2]), payload)

    assert response.status_code == 200
    assert response.json() == {
        "classifications": ["severe_delay", "on_time", "moderate_delay"]
    }


def test_classify_accepts_string_labels_from_model() -> None:
    payload = {"instances": [valid_flight_record()]}

    response = post_classify(FakeModel(["moderate_delay"]), payload)

    assert response.json() == {"classifications": ["moderate_delay"]}


def test_classify_empty_batch_returns_empty_list() -> None:
    response = post_classify(FakeModel([]), {"instances": []})

    assert response.status_code == 200
    assert response.json() == {"classifications": []}


def test_classify_malformed_payload_returns_422() -> None:
    record = valid_flight_record()
    del record["ORIGIN"]

    response = post_classify(FakeModel([1]), {"instances": [record]})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [("FL_DATE", "bad-date"), ("CRS_DEP_TIME", 1275)],
)
def test_classify_invalid_flight_fields_return_422(field: str, value: object) -> None:
    record = valid_flight_record()
    record[field] = value

    response = post_classify(FakeModel([1]), {"instances": [record]})

    assert response.status_code == 422


def test_classify_without_model_returns_503() -> None:
    response = post_classify(None, {"instances": [valid_flight_record()]})

    assert response.status_code == 503


def test_classify_unexpected_model_output_returns_500() -> None:
    response = post_classify(FakeModel([42]), {"instances": [valid_flight_record()]})

    assert response.status_code == 500
