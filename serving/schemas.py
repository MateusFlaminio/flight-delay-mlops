from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FlightRecord(BaseModel):
    # Model configuration to ignore unexpected extra fields sent by the evaluation server
    model_config = ConfigDict(extra="ignore")

    FL_DATE: str = Field(..., description="Flight date in YYYY-MM-DD format")
    OP_UNIQUE_CARRIER: str = Field(
        ..., min_length=2, description="Airline carrier code"
    )
    OP_CARRIER_FL_NUM: str = Field(..., description="Flight number")
    TAIL_NUM: str = Field(..., description="Aircraft tail number")
    ORIGIN: str = Field(..., min_length=3, max_length=3)
    DEST: str = Field(..., min_length=3, max_length=3)
    ORIGIN_STATE_ABR: str = Field(..., min_length=2, max_length=2)
    DEST_STATE_ABR: str = Field(..., min_length=2, max_length=2)
    CRS_DEP_TIME: int = Field(
        ..., ge=0, le=2400, description="Scheduled departure time"
    )
    CRS_ARR_TIME: int = Field(..., ge=0, le=2400, description="Scheduled arrival time")
    DEP_TIME_BLK: str = Field(..., description="Departure time block")
    ARR_TIME_BLK: str = Field(..., description="Arrival time block")
    CRS_ELAPSED_TIME: float = Field(
        ..., ge=0, description="Scheduled elapsed time in minutes"
    )
    DISTANCE: float = Field(..., ge=0, description="Distance in miles")


class BatchInferenceRequest(BaseModel):
    instances: list[FlightRecord]


class BatchInferenceResponse(BaseModel):
    classifications: list[Literal["on_time", "moderate_delay", "severe_delay"]]
