"""Request/response models for the debate API (spec §4.3)."""

from __future__ import annotations

from pydantic import BaseModel, Field

# DebateStatus lives in the domain layer so the persistence layer can use it
# without importing the API package (avoids a circular import). Re-exported here
# for backwards compatibility with existing API imports.
from src.models.debate import Configuration, DebateStatus

__all__ = ["DebateStatus", "StartDebateRequest", "StartDebateResponse"]


class StartDebateRequest(BaseModel):
    topic_id: str = "S1"
    configuration: Configuration = Configuration.B_HETEROGENEOUS
    agent_ids: list[int] | None = Field(
        default=None, description="Subset of agents; null = all configured agents."
    )
    max_rounds: int = Field(default=5, ge=1, le=20)
    convergence_threshold: int | None = Field(
        default=None, description="Agreeing agents to end; null = all participating agents."
    )


class StartDebateResponse(BaseModel):
    debate_id: str
    status: DebateStatus
