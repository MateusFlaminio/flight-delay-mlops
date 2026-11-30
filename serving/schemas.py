from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data.preprocess import parse_flight_dates


class FlightRecord(BaseModel):
    # Model configuration to ignore unexpected extra fields sent by the evaluation server
    model_config = ConfigDict(extra="ignore")

    DAY_OF_WEEK: int = Field(..., description="Day of the week (1=Monday, 7=Sunday)")
    FL_DATE: str = Field(..., description="Flight date in YYYY-MM-DD format")
    OP_UNIQUE_CARRIER: str = Field(
        ..., min_length=2, description="Airline carrier code"
    )
    ORIGIN: str = Field(..., min_length=3, max_length=3)
    ORIGIN_CITY_NAME: str = Field(..., description="Origin city name")
    DEST: str = Field(..., min_length=3, max_length=3)
    DEST_CITY_NAME: str = Field(..., description="Destination city name")
    CRS_DEP_TIME: int = Field(
        ..., ge=0, le=2400, description="Scheduled departure time"
    )
    CRS_ARR_TIME: int = Field(..., ge=0, le=2400, description="Scheduled arrival time")
    DISTANCE: float = Field(..., ge=0, description="Distance in miles")

    @field_validator("FL_DATE")
    @classmethod
    def validate_fl_date(cls, v: str) -> str:
        parse_flight_dates([v], errors="raise")
        return v

    @field_validator("CRS_DEP_TIME", "CRS_ARR_TIME")
    @classmethod
    def validate_hhmm(cls, v: int) -> int:
        if v % 100 >= 60:
            raise ValueError(f"Invalid HHMM time {v}: minutes must be < 60")
        return v


class BatchInferenceRequest(BaseModel):
    instances: list[FlightRecord]
    request_id: str
    mode: Literal["live", "sandbox"] = "live"


class BatchInferenceResponse(BaseModel):
    classifications: list[Literal["on_time", "moderate_delay", "severe_delay"]]


class GroundTruthRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    request_id: str
    mode: Literal["live", "sandbox"] = "live"
    labels: list[Literal["on_time", "moderate_delay", "severe_delay"]]
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
