"""In-memory debate service: runs debates as background tasks, streams updates.

Persistence (PostgreSQL) lands later; for now debates live in process memory.
Subscribers (WebSocket clients) get per-round updates via asyncio queues.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

import structlog

from src.analytics import compute_metrics
from src.api.schemas import DebateStatus
from src.config_loader import build_debate_config
from src.models.debate import Configuration, DebateState, SystemConfig
from src.orchestrator import DebateOrchestrator
from src.router import LLMRouter

logger = structlog.get_logger(__name__)


@dataclass
class DebateRecord:
    debate_id: str
    status: DebateStatus
    state: DebateState | None = None
    error: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)


class DebateService:
    def __init__(self, router: LLMRouter, agents: list[SystemConfig]) -> None:
        self._router = router
        self._agents = {a.agent_id: a for a in agents}
        self._records: dict[str, DebateRecord] = {}
        self._subscribers: dict[str, set[asyncio.Queue]] = {}

    # --- lifecycle ---------------------------------------------------------
    async def start_debate(
        self,
        *,
        topic_id: str,
        configuration: Configuration = Configuration.B_HETEROGENEOUS,
        agent_ids: list[int] | None = None,
        max_rounds: int = 5,
        convergence_threshold: int | None = None,
    ) -> str:
        ids = agent_ids or sorted(self._agents)
        missing = [i for i in ids if i not in self._agents]
        if missing:
            raise KeyError(f"unknown agent ids: {missing}")
        agents = [self._agents[i] for i in ids]

        config = build_debate_config(
            topic_id,
            configuration=configuration,
            max_rounds=max_rounds,
            convergence_threshold=convergence_threshold or len(agents),
            use_rag=configuration in (Configuration.C_HETERO_RAG, Configuration.D_HETERO_RAG_FT),
        )

        debate_id = uuid.uuid4().hex[:12]
        record = DebateRecord(debate_id=debate_id, status=DebateStatus.RUNNING)
        self._records[debate_id] = record
        record.task = asyncio.create_task(self._run(debate_id, agents, config))
        return debate_id

    async def _run(self, debate_id: str, agents, config) -> None:
        orchestrator = DebateOrchestrator(self._router, agents, config, debate_id=debate_id)
        record = self._records[debate_id]

        async def on_round(state: DebateState) -> None:
            record.state = state
            last = state.rounds[-1]
            await self._broadcast(
                debate_id,
                {
                    "type": "round",
                    "debate_id": debate_id,
                    "round_num": last.round_num,
                    "round": last.model_dump(mode="json"),
                    "metrics": compute_metrics(state).model_dump(mode="json"),
                    "converged": state.converged,
                },
            )

        try:
            record.state = await orchestrator.run(on_round=on_round)
            record.status = DebateStatus.COMPLETED
            await self._broadcast(
                debate_id, {"type": "complete", "debate_id": debate_id, "status": "completed"}
            )
        except Exception as exc:
            record.status = DebateStatus.FAILED
            record.error = str(exc)
            logger.exception("debate_failed", debate_id=debate_id)
            await self._broadcast(
                debate_id, {"type": "error", "debate_id": debate_id, "error": str(exc)}
            )

    # --- queries -----------------------------------------------------------
    def list_agents(self) -> list[dict]:
        return [
            {"agent_id": a.agent_id, "archetype": a.archetype, "model": a.model}
            for a in sorted(self._agents.values(), key=lambda x: x.agent_id)
        ]

    def get(self, debate_id: str) -> DebateRecord | None:
        return self._records.get(debate_id)

    def metrics(self, debate_id: str):
        record = self._records.get(debate_id)
        if record is None or record.state is None:
            return None
        return compute_metrics(record.state)

    # --- pub/sub for WebSocket --------------------------------------------
    def subscribe(self, debate_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(debate_id, set()).add(queue)
        return queue

    def unsubscribe(self, debate_id: str, queue: asyncio.Queue) -> None:
        subs = self._subscribers.get(debate_id)
        if subs:
            subs.discard(queue)

    async def _broadcast(self, debate_id: str, message: dict) -> None:
        for queue in self._subscribers.get(debate_id, set()):
            queue.put_nowait(message)
