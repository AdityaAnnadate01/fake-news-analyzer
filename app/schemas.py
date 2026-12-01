"""Request and response shapes for the API (FastAPI turns these into Swagger docs)."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class IngestRequest(BaseModel):
    query: str = Field("politics", min_length=1, max_length=200, description="Search term")
    limit: int = Field(20, ge=1, le=50, description="How many articles to fetch")


class IngestResponse(BaseModel):
    fetched: int
    added: int
    duplicates: int
    too_short: int


class ArticleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    title: str
    url: str
    published_at: datetime | None
    section: str | None
    model_label: str
    prob_real: float
    prob_fake: float
    human_label: str | None


class ArticleDetail(ArticleOut):
    body: str


class LabelRequest(BaseModel):
    label: Literal["fake", "real"]


class SectionStats(BaseModel):
    section: str
    total: int
    fake: int
    real: int
    uncertain: int
    fake_rate: float  # share of this section's articles the model called fake


class StatsResponse(BaseModel):
    total: int
    reviewed: int
    model_labels: dict[str, int]
    human_labels: dict[str, int]
    # Share of reviewed articles where the model agreed with the human
    # (articles the model called "uncertain" are not counted).
    agreement_rate: float | None
    by_section: list[SectionStats]
