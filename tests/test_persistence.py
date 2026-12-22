"""Integration tests for the persistence layer (real PostgreSQL).

Runs against a dedicated ``angry_agents_test`` database, created on the fly. If
no PostgreSQL is reachable (e.g. Docker not running), every test SKIPS so the
suite stays green offline.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from src.analytics import compute_metrics
from src.api.schemas import DebateStatus
from src.models.agent_response import AgentResponse, RagCitation, Vote
from src.models.debate import DebateConfig, DebateState, RoundState
from src.persistence import DebateRepository, make_session_factory
from src.persistence.models import Base
from src.settings import get_settings

TEST_DB = "angry_agents_test"


def _dsn(db: str) -> str:
    s = get_settings()
    return (
        f"postgresql+psycopg://{s.postgres_user}:{s.postgres_password}"
        f"@{s.postgres_host}:{s.postgres_port}/{db}"
    )


def _response(agent_id, conviction, vote, *, round_num=0, targets=(), cite=False):
    return AgentResponse(
        agent_id=agent_id,
        round=round_num,
        position=f"position of {agent_id}",
        conviction_score=conviction,
        target_agents=list(targets),
        arguments=["because"],
        rag_citations=[RagCitation(source="Media A", excerpt="x")] if cite else [],
        vote=vote,
    )


def _state(debate_id="persist_test") -> DebateState:
    cfg = DebateConfig(topic_id="S1", question="q?")
    state = DebateState(debate_id=debate_id, config=cfg)
    state = state.with_round(
        RoundState(
            round_num=0,
            responses=(
                _response(1, 8, Vote.PROBABLE, targets=[3], cite=True),
                _response(2, 3, Vote.IMPROBABLE, targets=[3]),
                _response(3, 5, Vote.ABSTENTION),
            ),
        )
    )
    state = state.with_round(
        RoundState(
            round_num=1,
            responses=(
                _response(1, 7, Vote.PROBABLE, round_num=1),
                _response(2, 6, Vote.PROBABLE, round_num=1),
                _response(3, 6, Vote.PROBABLE, round_num=1),
            ),
        ),
        converged=True,
    )
    return state


@pytest_asyncio.fixture
async def repo():
    maint = create_async_engine(_dsn("postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with maint.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": TEST_DB}
            )
            if not exists:
                await conn.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    except Exception as exc:  # pragma: no cover - environment dependent
        await maint.dispose()
        pytest.skip(f"PostgreSQL not available: {exc}")
    await maint.dispose()

    engine = create_async_engine(_dsn(TEST_DB))
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield DebateRepository(make_session_factory(engine))
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


async def test_save_and_reconstruct_roundtrip(repo):
    state = _state()
    await repo.save(state, status=DebateStatus.COMPLETED, metrics=compute_metrics(state))

    stored = await repo.get("persist_test")
    assert stored is not None
    assert stored.summary.status is DebateStatus.COMPLETED
    assert stored.summary.converged is True
    assert stored.summary.n_rounds == 2
    # Verbatim reconstruction of the immutable state.
    assert stored.state == state
    # First response kept its citation and target.
    r0 = stored.state.rounds[0].responses[0]
    assert r0.target_agents == [3]
    assert r0.rag_citations[0].source == "Media A"


async def test_metrics_persisted(repo):
    state = _state()
    metrics = compute_metrics(state)
    await repo.save(state, status=DebateStatus.COMPLETED, metrics=metrics)
    stored = await repo.get("persist_test")
    assert stored.metrics is not None
    assert stored.metrics.debate_id == "persist_test"
    assert stored.metrics.n_rounds == 2


async def test_get_missing_returns_none(repo):
    assert await repo.get("nope") is None
    assert await repo.get_state("nope") is None


async def test_upsert_overwrites_in_place(repo):
    state = _state()
    await repo.save(state, status=DebateStatus.RUNNING)
    await repo.save(state, status=DebateStatus.COMPLETED, metrics=compute_metrics(state))

    listing = await repo.list_debates()
    assert len(listing) == 1  # same id -> one row
    assert listing[0].status is DebateStatus.COMPLETED


async def test_list_orders_and_limits(repo):
    for i in range(3):
        await repo.save(_state(f"d{i}"), status=DebateStatus.COMPLETED)
    listing = await repo.list_debates(limit=2)
    assert len(listing) == 2
    assert all(isinstance(s.debate_id, str) for s in listing)


async def test_delete(repo):
    await repo.save(_state(), status=DebateStatus.COMPLETED)
    assert await repo.delete("persist_test") is True
    assert await repo.delete("persist_test") is False
    assert await repo.get("persist_test") is None


async def test_failed_status_with_error(repo):
    state = _state()
    await repo.save(state, status=DebateStatus.FAILED, error="boom")
    stored = await repo.get("persist_test")
    assert stored.summary.status is DebateStatus.FAILED
    assert stored.error == "boom"


# --- full-stack: API persists a real run and serves it from the DB ----------

import json  # noqa: E402

from httpx import ASGITransport, AsyncClient  # noqa: E402
from src.api import create_app  # noqa: E402
from src.api.service import DebateService  # noqa: E402
from src.models.debate import SystemConfig  # noqa: E402
from src.router.base import CompletionResult  # noqa: E402


class _FakeRouter:
    async def complete(self, agent, prompt, *, temperature, max_tokens, json_mode=True):
        content = json.dumps(
            {
                "agent_id": agent.agent_id,
                "round": 0,
                "position": "p",
                "conviction_score": 6,
                "target_agents": [],
                "arguments": ["a"],
                "rag_citations": [],
                "vote": "probable",
                "position_changed": False,
                "change_reason": None,
            }
        )
        return CompletionResult(agent_id=agent.agent_id, model="fake", content=content)


def _fake_agents(n=2):
    return [
        SystemConfig(
            agent_id=i, archetype=f"A{i}", provider="fake", model="fake/m", system_prompt="p"
        )
        for i in range(1, n + 1)
    ]


async def test_api_persists_run_and_serves_from_db(repo):
    service = DebateService(_FakeRouter(), _fake_agents(2), repository=repo)
    app = create_app(service)
    # ASGITransport skips lifespan, so the injected test-DB repository stays wired.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(
            "/debates", json={"topic_id": "S1", "agent_ids": [1, 2], "max_rounds": 1}
        )
        debate_id = resp.json()["debate_id"]
        record = service.get(debate_id)
        assert record is not None and record.task is not None
        await record.task  # wait for completion + persistence

        history = (await client.get("/debates")).json()
        assert any(h["debate_id"] == debate_id for h in history)

        # Drop the in-memory record to force the database fallback path.
        service._records.clear()
        exported = await client.get(f"/debates/{debate_id}/export.json")
        assert exported.status_code == 200
        assert exported.json()["state"]["debate_id"] == debate_id
