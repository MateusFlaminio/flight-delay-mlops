"""API related tests."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from serving.app import app
from serving.schemas import BatchInferenceRequest

client = TestClient(app)


def test_health_check() -> None:
    """Ensure the health endpoint returns 200 OK and healthy status."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def valid_flight_record() -> dict[str, object]:
    return {
        "FL_DATE": "2024-01-15",
        "OP_UNIQUE_CARRIER": "AA",
        "OP_CARRIER_FL_NUM": "1234",
        "TAIL_NUM": "N123AA",
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "ORIGIN_STATE_ABR": "NY",
        "DEST_STATE_ABR": "CA",
        "CRS_DEP_TIME": 800,
        "CRS_ARR_TIME": 1100,
        "DEP_TIME_BLK": "0800-0859",
        "ARR_TIME_BLK": "1100-1159",
        "CRS_ELAPSED_TIME": 360.0,
        "DISTANCE": 2475.0,
    }


def test_valid_payload_parses_into_batch_inference_request() -> None:
    payload = {"instances": [valid_flight_record()]}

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
