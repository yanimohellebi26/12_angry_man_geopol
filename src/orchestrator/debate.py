"""Debate orchestrator — the Foreman (spec §7).

Runs structured rounds: builds each agent's prompt, fires all agents in PARALLEL
(bounded by the router's per-provider semaphores), validates JSON with a single
correction retry, then checks convergence. State is immutable: each round returns
a new DebateState.
"""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Awaitable, Callable, Sequence

import structlog
from pydantic import ValidationError

from src.agents.prompt_builder import build_user_prompt
from src.models.agent_response import AgentResponse, RagCitation, Vote
from src.models.debate import AgentFailure, DebateConfig, DebateState, RoundState, SystemConfig
from src.orchestrator.json_extract import parse_agent_response
from src.rag import RagPipeline
from src.router import LLMRouter, RouterError

logger = structlog.get_logger(__name__)

_CORRECTION = (
    "\n\nTa reponse precedente n'etait pas un JSON valide conforme au schema. "
    "Renvoie UNIQUEMENT l'objet JSON, rien d'autre."
)


class DebateOrchestrator:
    """Coordinates one debate run end-to-end."""

    def __init__(
        self,
        router: LLMRouter,
        agents: Sequence[SystemConfig],
        config: DebateConfig,
        debate_id: str | None = None,
        rag: RagPipeline | None = None,
    ) -> None:
        self._router = router
        self._agents = tuple(sorted(agents, key=lambda a: a.agent_id))
        self._config = config
        self._debate_id = debate_id or uuid.uuid4().hex[:12]
        self._rag = rag
        self._citations: tuple[RagCitation, ...] = ()

    async def run(
        self, on_round: Callable[[DebateState], Awaitable[None]] | None = None
    ) -> DebateState:
        """Run up to max_rounds, ending early on convergence if configured to.

        `on_round` (optional) is awaited after each round with the cumulative
        state — used by the API to stream rounds + metrics live.
        """
        state = DebateState(debate_id=self._debate_id, config=self._config)
        if self._rag is not None and self._config.use_rag:
            self._citations = tuple(
                self._rag.retrieve(self._config.question, top_k=self._config.rag_top_k)
            )
            logger.info(
                "rag_context_loaded", debate_id=self._debate_id, citations=len(self._citations)
            )
        for round_num in range(self._config.max_rounds):
            round_state = await self._run_round(state, round_num)
            converged = self._is_converged(round_state)
            state = state.with_round(round_state, converged=converged)
            logger.info(
                "round_complete",
                debate_id=state.debate_id,
                round=round_num,
                converged=converged,
                tally={v.value: c for v, c in round_state.vote_tally().items()},
            )
            if on_round is not None:
                await on_round(state)
            if converged and self._config.stop_on_convergence:
                break
        return state

    async def _run_round(self, state: DebateState, round_num: int) -> RoundState:
        outcomes = await asyncio.gather(
            *(self._agent_turn(agent, state, round_num) for agent in self._agents)
        )
        return RoundState(
            round_num=round_num,
            responses=tuple(o for o in outcomes if isinstance(o, AgentResponse)),
            failures=tuple(o for o in outcomes if isinstance(o, AgentFailure)),
        )

    async def _agent_turn(
        self, agent: SystemConfig, state: DebateState, round_num: int
    ) -> AgentResponse | AgentFailure:
        base_prompt = build_user_prompt(
            agent, self._config.question, state, round_num, self._citations
        )
        reason = "invalid_response"
        for attempt in range(2):  # first try + one JSON-correction retry
            prompt = base_prompt if attempt == 0 else base_prompt + _CORRECTION
            try:
                result = await self._router.complete(
                    agent,
                    prompt,
                    temperature=self._config.temperature,
                    max_tokens=agent.max_tokens or self._config.max_tokens,
                    json_mode=agent.json_mode,
                )
                response = parse_agent_response(
                    result.content, agent_id=agent.agent_id, round_num=round_num
                )
                return response.model_copy(
                    update={"served_model": result.model, "used_fallback": result.used_fallback}
                )
            except (ValueError, ValidationError) as exc:
                logger.warning(
                    "agent_parse_failed",
                    agent_id=agent.agent_id,
                    round=round_num,
                    attempt=attempt,
                    error=str(exc),
                )
            except RouterError as exc:
                reason = "router_error"
                logger.warning(
                    "agent_router_failed",
                    agent_id=agent.agent_id,
                    round=round_num,
                    error=str(exc),
                )
                break  # provider chain down; correction won't help

        # The seat stays empty this round: the debate goes on without inventing an opinion.
        return AgentFailure(
            agent_id=agent.agent_id, round=round_num, reason=reason, attempts=attempt + 1
        )

    def _is_converged(self, round_state: RoundState) -> bool:
        """Consensus when one decisive vote reaches the threshold.

        The threshold is a share of the seats, applied to the agents who answered: one
        provider outage must not make consensus impossible. An abstention is an answer and
        still counts against it. No verdict when fewer than half of the seats answered.
        """
        answered = len(round_state.responses)
        if answered == 0 or answered * 2 < len(self._agents):
            return False
        tally = round_state.vote_tally()
        decisive = max(tally[Vote.PROBABLE], tally[Vote.IMPROBABLE])
        needed = math.ceil(self._config.convergence_threshold * answered / len(self._agents))
        return decisive >= needed
