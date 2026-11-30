"""Request and response shapes for the API (FastAPI turns these into Swagger docs)."""
from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50_000, description="Article text to analyse")
    explain: bool = Field(True, description="Include the words that influenced the result")


class Signal(BaseModel):
    term: str
    pushes_toward: Literal["fake", "real"]
    weight: float


class PredictResponse(BaseModel):
    label: Literal["fake", "real", "uncertain"]
    probability_real: float
    probability_fake: float
    word_count: int
    disclaimer: str
    top_signals: list[Signal] = []
