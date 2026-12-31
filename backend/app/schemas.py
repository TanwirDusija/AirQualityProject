from datetime import datetime
from math import isfinite
from typing import Dict

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    features: Dict[str, float] = Field(min_length=1)

    @field_validator("features")
    @classmethod
    def values_must_be_finite(cls, values):
        for name, value in values.items():
            if not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        return values
