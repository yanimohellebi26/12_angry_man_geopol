"""Debate configuration and immutable state (spec §7, §9).

State is immutable: `RoundState` and `DebateState` are frozen. Advancing a debate
returns a *new* `DebateState` with the round appended, never mutates the existing
one — this keeps the full history safe to persist and analyse.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.agent_response import NUM_AGENTS, AgentResponse, Vote


class Configuration(StrEnum):
    """Experimental configurations (spec §9.1)."""

    A_HOMOGENEOUS = "A"  # same model (GPT-5), different prompts, no RAG
    B_HETEROGENEOUS = "B"  # different models, no RAG
    C_HETERO_RAG = "C"  # heterogeneous + real-time RAG
    D_HETERO_RAG_FT = "D"  # C + fine-tuned agents 9 & 12


class DebateStatus(StrEnum):
    """Lifecycle state of a debate run (domain-level; re-exported by the API)."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class VoteMode(StrEnum):
    """Whether individual votes are revealed (spec §7.3)."""

    SECRET = "secret"
    PUBLIC = "public"


class DebateConfig(BaseModel):
    """Parameters for a single debate run (one of the 120 experimental runs)."""

    model_config = ConfigDict(frozen=True)

    topic_id: str = Field(..., description="Subject id, e.g. 'S1'.")
    question: str = Field(..., min_length=1)
    # What each vote claims about the question. None on debates recorded before
    # 2026-12-22, whose prompt did not define the two votes.
    vote_probable: str | None = None
    vote_improbable: str | None = None
    configuration: Configuration = Configuration.B_HETEROGENEOUS
    max_rounds: int = Field(default=10, ge=1)
    vote_every: int = Field(default=3, ge=1, description="Formal vote cadence in rounds.")
    convergence_threshold: int = Field(
        default=10, ge=1, le=NUM_AGENTS, description="Agreeing agents needed to end (10/12)."
    )
    stop_on_convergence: bool = Field(
        default=True, description="False = always play max_rounds (comparable debates)."
    )
    use_rag: bool = False
    inject_breaking_news_at: int | None = Field(
        default=None, description="Round at which to inject a breaking-news event, or None."
    )
    vote_mode: VoteMode = VoteMode.SECRET
    temperature: float = 0.7
    max_tokens: int = 500
    rag_top_k: int = 5
    seed: int = 42


class AgentFailure(BaseModel):
    """A reply that never came: a missing observation, not an abstention."""

    model_config = ConfigDict(frozen=True)

    agent_id: int = Field(..., ge=1, le=NUM_AGENTS)
    round: int = Field(..., ge=0)
    reason: Literal["invalid_response", "router_error"]
    attempts: int = Field(..., ge=1)


class RoundState(BaseModel):
    """Immutable snapshot of one debate round."""

    model_config = ConfigDict(frozen=True)

    round_num: int = Field(..., ge=0)
    responses: tuple[AgentResponse, ...] = Field(default_factory=tuple)
    failures: tuple[AgentFailure, ...] = Field(default_factory=tuple)
    breaking_news: str | None = None

    def vote_tally(self) -> dict[Vote, int]:
        """Count votes cast this round."""
        tally: dict[Vote, int] = dict.fromkeys(Vote, 0)
        for response in self.responses:
            tally[response.vote] += 1
        return tally

    def conviction_vector(self) -> tuple[int, ...]:
        """Conviction scores ordered by agent_id — the V(t) vector of spec §8.1."""
        by_id = {r.agent_id: r.conviction_score for r in self.responses}
        return tuple(by_id[i] for i in sorted(by_id))


class DebateState(BaseModel):
    """Immutable full debate history. Append rounds via `with_round`."""

    model_config = ConfigDict(frozen=True)

    debate_id: str
    config: DebateConfig
    rounds: tuple[RoundState, ...] = Field(default_factory=tuple)
    converged: bool = False

    def with_round(self, round_state: RoundState, *, converged: bool = False) -> DebateState:
        """Return a new state with `round_state` appended (no mutation)."""
        return self.model_copy(
            update={"rounds": (*self.rounds, round_state), "converged": converged}
        )

    @property
    def current_round(self) -> int:
        return len(self.rounds)


class SystemConfig(BaseModel):
    """Resolved per-agent runtime config, loaded from config/agents.yaml."""

    model_config = ConfigDict(frozen=True)

    agent_id: int = Field(..., ge=1, le=NUM_AGENTS)
    archetype: str
    provider: str
    model: str
    is_local: bool = False
    fallback_model: str | None = None
    # Some models (e.g. Qwen3 on Groq) reject provider-side strict JSON mode
    # because they emit <think> blocks; set False to rely on prompt + extractor.
    json_mode: bool = True
    # Appended verbatim to the user prompt. E.g. "/no_think" disables Qwen3's
    # reasoning so it emits the JSON directly instead of burning tokens thinking.
    prompt_suffix: str = ""
    # Per-agent max_tokens override. Reasoning models (gpt-5-mini) burn the
    # global cap on hidden reasoning before emitting output -> give them headroom.
    max_tokens: int | None = None
    system_prompt: str
    rag_sources: tuple[str, ...] = Field(default_factory=tuple)
    scrape_frequency: str | None = None
