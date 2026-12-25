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
from src.persistence import DebateRepository, DebateSummary, StoredDebate
from src.rag import RagPipeline
from src.router import LLMRouter
from src.settings import get_settings

logger = structlog.get_logger(__name__)


class NoAnswerError(RuntimeError):
    """A round in which no agent gave a valid answer: the debate cannot go on."""


@dataclass
class DebateRecord:
    debate_id: str
    status: DebateStatus
    state: DebateState | None = None
    error: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)


class DebateService:
    def __init__(
        self,
        router: LLMRouter,
        agents: list[SystemConfig],
        *,
        repository: DebateRepository | None = None,
        rag: RagPipeline | None = None,
    ) -> None:
        self._router = router
        self._agents = {a.agent_id: a for a in agents}
        self._records: dict[str, DebateRecord] = {}
        self._subscribers: dict[str, set[asyncio.Queue]] = {}
        self._repository = repository
        self._rag = rag

    def _ensure_rag(self) -> RagPipeline:
        """Lazily build + index the frozen corpus once, then reuse it.

        Reranking (3rd RAG layer) is enabled only when ``rag_rerank`` is set and a
        Cohere key is present, so Config C stays free by default.
        """
        if self._rag is None:
            settings = get_settings()
            reranker = None
            if settings.rag_rerank and settings.cohere_api_key:
                from src.rag import CohereReranker

                reranker = CohereReranker(settings.cohere_api_key)
                logger.info("rag_rerank_enabled")
            pipeline = RagPipeline.build(reranker=reranker)
            pipeline.index_corpus()
            self._rag = pipeline
        return self._rag

    @property
    def repository(self) -> DebateRepository | None:
        return self._repository

    def attach_repository(self, repository: DebateRepository | None) -> None:
        """Wire a repository after construction (used by the app lifespan)."""
        self._repository = repository

    async def _persist(
        self,
        state: DebateState,
        status: DebateStatus,
        *,
        metrics=None,
        error: str | None = None,
    ) -> None:
        """Best-effort persistence — a DB hiccup must never crash a live debate."""
        if self._repository is None:
            return
        try:
            await self._repository.save(state, status=status, metrics=metrics, error=error)
        except Exception:
            logger.warning("persist_failed", debate_id=state.debate_id, exc_info=True)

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
        rag = self._ensure_rag() if config.use_rag else None
        orchestrator = DebateOrchestrator(
            self._router, agents, config, debate_id=debate_id, rag=rag
        )
        record = self._records[debate_id]

        async def on_round(state: DebateState) -> None:
            record.state = state
            last = state.rounds[-1]
            if not last.responses:  # every provider down: stop instead of playing empty rounds
                raise NoAnswerError(f"no agent answered in round {last.round_num + 1}")
            metrics = compute_metrics(state)
            await self._persist(state, DebateStatus.RUNNING, metrics=metrics)
            await self._broadcast(
                debate_id,
                {
                    "type": "round",
                    "debate_id": debate_id,
                    "round_num": last.round_num,
                    "round": last.model_dump(mode="json"),
                    "metrics": metrics.model_dump(mode="json"),
                    "converged": state.converged,
                },
            )

        try:
            record.state = await orchestrator.run(on_round=on_round)
            record.status = DebateStatus.COMPLETED
            await self._persist(
                record.state, DebateStatus.COMPLETED, metrics=compute_metrics(record.state)
            )
            await self._broadcast(debate_id, self.final_message(record))
        except Exception as exc:
            record.status = DebateStatus.FAILED
            record.error = str(exc)
            logger.exception("debate_failed", debate_id=debate_id)
            if record.state is not None:
                await self._persist(record.state, DebateStatus.FAILED, error=str(exc))
            await self._broadcast(debate_id, self.final_message(record))

    @staticmethod
    def final_message(record: DebateRecord) -> dict:
        """The WebSocket message that ends a debate, completed or failed."""
        if record.status is DebateStatus.FAILED:
            return {"type": "error", "debate_id": record.debate_id, "error": record.error}
        return {"type": "complete", "debate_id": record.debate_id, "status": "completed"}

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

    async def history(self, *, limit: int = 50, offset: int = 0) -> list[DebateSummary]:
        """Persisted debate summaries, newest first. Empty without a repository."""
        if self._repository is None:
            return []
        return await self._repository.list_debates(limit=limit, offset=offset)

    async def load(self, debate_id: str) -> StoredDebate | None:
        """Reconstruct a persisted debate from the database (None if absent/no DB)."""
        if self._repository is None:
            return None
        return await self._repository.get(debate_id)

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
