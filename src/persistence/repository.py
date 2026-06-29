"""Repository over the ``debates`` table — the only persistence entry point.

Business code depends on this interface, not on SQLAlchemy. It maps between the
immutable domain models (:class:`DebateState`, :class:`DebateMetrics`) and the
ORM row, reconstructing a verbatim ``DebateState`` from the stored JSONB.
"""

from __future__ import annotations

from datetime import datetime
from typing import cast

from pydantic import BaseModel, ConfigDict
from sqlalchemy import CursorResult, delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.analytics.summary import DebateMetrics
from src.models.debate import DebateState, DebateStatus
from src.persistence.models import DebateRow


class DebateSummary(BaseModel):
    """Lightweight row for listings (no heavy state/metrics blobs)."""

    model_config = ConfigDict(frozen=True)

    debate_id: str
    topic_id: str
    configuration: str
    status: DebateStatus
    converged: bool
    n_rounds: int
    created_at: datetime
    updated_at: datetime


class StoredDebate(BaseModel):
    """A fully-reconstructed persisted debate."""

    model_config = ConfigDict(frozen=True)

    summary: DebateSummary
    state: DebateState
    metrics: DebateMetrics | None
    error: str | None


def _summary_from_row(row: DebateRow) -> DebateSummary:
    return DebateSummary(
        debate_id=row.debate_id,
        topic_id=row.topic_id,
        configuration=row.configuration,
        status=DebateStatus(row.status),
        converged=row.converged,
        n_rounds=row.n_rounds,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class DebateRepository:
    """Async CRUD for debates. Upserts by ``debate_id`` so re-saving a running
    debate each round overwrites the prior snapshot in place."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sf = session_factory

    async def save(
        self,
        state: DebateState,
        *,
        status: DebateStatus,
        metrics: DebateMetrics | None = None,
        error: str | None = None,
    ) -> None:
        payload = {
            "topic_id": state.config.topic_id,
            "configuration": state.config.configuration.value,
            "status": status.value,
            "converged": state.converged,
            "n_rounds": state.current_round,
            "error": error,
            "state": state.model_dump(mode="json"),
            "metrics": metrics.model_dump(mode="json") if metrics else None,
        }
        async with self._sf() as session, session.begin():
            row = await session.get(DebateRow, state.debate_id)
            if row is None:
                session.add(DebateRow(debate_id=state.debate_id, **payload))
            else:
                for key, value in payload.items():
                    setattr(row, key, value)

    async def get(self, debate_id: str) -> StoredDebate | None:
        async with self._sf() as session:
            row = await session.get(DebateRow, debate_id)
            if row is None:
                return None
            return StoredDebate(
                summary=_summary_from_row(row),
                state=DebateState.model_validate(row.state),
                metrics=DebateMetrics.model_validate(row.metrics) if row.metrics else None,
                error=row.error,
            )

    async def get_state(self, debate_id: str) -> DebateState | None:
        stored = await self.get(debate_id)
        return stored.state if stored else None

    async def list_debates(self, *, limit: int = 50, offset: int = 0) -> list[DebateSummary]:
        stmt = (
            select(DebateRow)
            .order_by(DebateRow.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        async with self._sf() as session:
            rows = (await session.execute(stmt)).scalars().all()
            return [_summary_from_row(r) for r in rows]

    async def delete(self, debate_id: str) -> bool:
        async with self._sf() as session, session.begin():
            result = cast(
                "CursorResult",
                await session.execute(delete(DebateRow).where(DebateRow.debate_id == debate_id)),
            )
            return result.rowcount > 0
