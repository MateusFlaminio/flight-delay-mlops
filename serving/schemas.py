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

    @field_validator("instances")
    @classmethod
    def validate_fl_dates(cls, instances: list[FlightRecord]) -> list[FlightRecord]:
        """Check every FL_DATE in one vectorised parse.

        Checking each record on its own built a pandas Series per flight: about
        0.5 ms each on VM2, i.e. ~530 ms of a 1,000-flight batch's ~660 ms.
        """
        if not instances:
            return instances
        dates = parse_flight_dates(
            [record.FL_DATE for record in instances], errors="coerce"
        )
        invalid = [i for i, bad in enumerate(dates.isna()) if bad]
        if invalid:
            first = invalid[0]
            raise ValueError(
                f"FL_DATE is invalid in {len(invalid)} instance(s), first at index "
                f"{first} ({instances[first].FL_DATE!r}); expected YYYY-MM-DD or "
                "M/D/YYYY hh:mm:ss AM"
            )
        return instances


class BatchInferenceResponse(BaseModel):
    classifications: list[Literal["on_time", "moderate_delay", "severe_delay"]]


class GroundTruthRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    request_id: str
    mode: Literal["live", "sandbox"] = "live"
    labels: list[Literal["on_time", "moderate_delay", "severe_delay"]]
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
