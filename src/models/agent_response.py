"""Agent response contract — the strict JSON every agent must return (spec §7.2).

This is the single most important schema in the system: the orchestrator validates
every LLM reply against it, rejects malformed output (max 2 retries), and logs
parse failures per model for later analysis.

All models are frozen (immutable) per project coding style: validated data is never
mutated in place; transformations return new instances.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NUM_AGENTS = 12
MIN_CONVICTION = 1
MAX_CONVICTION = 10


class Vote(StrEnum):
    """Formal vote cast by an agent each voting round (spec §7.1)."""

    PROBABLE = "probable"
    IMPROBABLE = "improbable"
    ABSTENTION = "abstention"


class RagCitation(BaseModel):
    """A single grounding citation injected from the RAG pipeline."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(..., min_length=1, description="Source name, e.g. 'Note synthetique'.")
    excerpt: str = Field(default="", description="Quoted snippet the agent relied on, if given.")


def _loose_citation(item: Any) -> Any:
    if isinstance(item, RagCitation):
        return item
    if not isinstance(item, dict):
        return {"source": str(item)}
    excerpt = item.get("excerpt")
    return {
        "source": str(item.get("source") or "unnamed"),
        "excerpt": "" if excerpt is None else str(excerpt),
    }


class AgentResponse(BaseModel):
    """Strict per-round agent output. Matches the JSON schema in spec §7.2.

    Example::

        {
          "agent_id": 1, "round": 3, "position": "...",
          "conviction_score": 7, "target_agents": [2, 9],
          "arguments": ["..."], "rag_citations": [{"source": "Note synthetique", "excerpt": "..."}],
          "vote": "probable", "position_changed": true, "change_reason": "..."
        }
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: int = Field(..., ge=1, le=NUM_AGENTS)
    round: int = Field(..., ge=0)
    position: str = Field(..., min_length=1)
    conviction_score: int = Field(..., ge=MIN_CONVICTION, le=MAX_CONVICTION)
    target_agents: list[int] = Field(default_factory=list)
    arguments: list[str] = Field(default_factory=list)
    rag_citations: list[RagCitation] = Field(default_factory=list)
    vote: Vote
    position_changed: bool = False
    change_reason: str | None = None
    # Stamped by the orchestrator, never read from the LLM's JSON: the model that
    # actually produced this reply (the seat's model, or its fallback).
    served_model: str | None = None
    used_fallback: bool = False

    @field_validator("rag_citations", mode="before")
    @classmethod
    def _accept_loose_citations(cls, value: Any) -> Any:
        """Small models often cite as ``"[3]"`` or ``{"source": [3]}``. Refusing the whole
        reply for that lost 17% of the votes when notes were in the prompt, and almost none
        without them, so the citation is kept as text and the vote counts."""
        if value is None:
            return []
        if not isinstance(value, list):
            value = [value]
        return [_loose_citation(item) for item in value if item not in ("", None, [], {})]

    @field_validator("target_agents")
    @classmethod
    def _validate_targets(cls, agents: list[int]) -> list[int]:
        """Targets must reference real agents (1..12) and not the agent itself
        is checked at the orchestrator level (needs agent_id context)."""
        for target in agents:
            if not (1 <= target <= NUM_AGENTS):
                raise ValueError(f"target_agent {target} out of range 1..{NUM_AGENTS}")
        return agents

    @model_validator(mode="after")
    def _reason_required_when_changed(self) -> Self:
        # Runs unconditionally (unlike a field validator on a defaulted field).
        if self.position_changed and not self.change_reason:
            raise ValueError("change_reason is required when position_changed is true")
        return self
