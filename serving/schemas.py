from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
    CRS_ELAPSED_TIME: float = Field(
        ..., ge=0, description="Scheduled elapsed time in minutes"
    )
    DISTANCE: float = Field(..., ge=0, description="Distance in miles")


class BatchInferenceRequest(BaseModel):
    instances: list[FlightRecord]


class BatchInferenceResponse(BaseModel):
    classifications: list[Literal["on_time", "moderate_delay", "severe_delay"]]
