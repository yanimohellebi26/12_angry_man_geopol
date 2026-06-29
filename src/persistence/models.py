"""SQLAlchemy ORM mapping for persisted debates (spec §0.2 storage).

One table, ``debates``. Queryable scalar columns sit alongside two JSONB blobs:
``state`` holds the full immutable :class:`DebateState` snapshot (lossless — the
debate can be reconstructed verbatim), ``metrics`` holds the computed §8 bundle.
Tabular analysis is served by ``src.analytics.export`` / CSV, so the schema stays
deliberately simple rather than fully normalised.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all persistence models."""


class DebateRow(Base):
    __tablename__ = "debates"

    debate_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    topic_id: Mapped[str] = mapped_column(String(32), index=True)
    configuration: Mapped[str] = mapped_column(String(8), index=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    converged: Mapped[bool] = mapped_column(Boolean, default=False)
    n_rounds: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    state: Mapped[dict] = mapped_column(JSONB)
    metrics: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
