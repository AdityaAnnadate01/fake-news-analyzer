"""Database tables."""
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Article(Base):
    """A news article we fetched, what the model said, and (optionally) what a human said."""

    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(50), default="guardian")
    external_id: Mapped[str] = mapped_column(String(500), unique=True, index=True)
    url: Mapped[str] = mapped_column(String(1000))
    title: Mapped[str] = mapped_column(Text)
    body: Mapped[str] = mapped_column(Text)
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    section: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    # What the model predicted when the article was ingested
    model_label: Mapped[str] = mapped_column(String(20))
    prob_real: Mapped[float] = mapped_column(Float)
    prob_fake: Mapped[float] = mapped_column(Float)

    # What a person decided after checking (None until reviewed)
    human_label: Mapped[str | None] = mapped_column(String(20), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
