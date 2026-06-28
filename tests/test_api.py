"""API tests — service lifecycle, pub/sub, REST endpoints (mocked router)."""

import json

import pytest
from fastapi.testclient import TestClient
from src.api import DebateService, create_app
from src.api.schemas import DebateStatus
from src.models.debate import SystemConfig
from src.router.base import CompletionResult


def _agents(n: int = 2) -> list[SystemConfig]:
    return [
        SystemConfig(
            agent_id=i,
            archetype=f"Agent {i}",
            provider="fake",
            model="fake/model",
            is_local=False,
            system_prompt=f"persona {i}",
        )
        for i in range(1, n + 1)
    ]


def _vote_content(vote: str):
    def fn(agent, prompt, idx):
        return json.dumps(
            {
                "agent_id": agent.agent_id,
                "round": 0,
                "position": "p",
                "conviction_score": 6,
                "target_agents": [],
                "arguments": ["a"],
                "rag_citations": [],
                "vote": vote,
                "position_changed": False,
                "change_reason": None,
            }
        )

    return fn


class FakeRouter:
    def __init__(self, content_fn):
        self._fn = content_fn

    async def complete(self, agent, prompt, *, temperature, max_tokens, json_mode=True):
        return CompletionResult(
            agent_id=agent.agent_id, model="fake", content=self._fn(agent, prompt, 0)
        )


async def test_service_runs_and_stores_debate():
    svc = DebateService(FakeRouter(_vote_content("probable")), _agents(2))
    debate_id = await svc.start_debate(topic_id="S1", agent_ids=[1, 2], max_rounds=1)
    await svc.get(debate_id).task

    rec = svc.get(debate_id)
    assert rec.status is DebateStatus.COMPLETED
    assert rec.state.current_round == 1
    assert svc.metrics(debate_id) is not None


async def test_service_broadcasts_round_and_complete():
    svc = DebateService(FakeRouter(_vote_content("improbable")), _agents(2))
    debate_id = await svc.start_debate(topic_id="S1", agent_ids=[1, 2], max_rounds=1)
    queue = svc.subscribe(debate_id)  # before the task runs
    await svc.get(debate_id).task

    types = []
    while not queue.empty():
        types.append(queue.get_nowait()["type"])
    assert "round" in types
    assert "complete" in types


async def test_service_rejects_unknown_agent():
    svc = DebateService(FakeRouter(_vote_content("probable")), _agents(2))
    with pytest.raises(KeyError):
        await svc.start_debate(topic_id="S1", agent_ids=[99], max_rounds=1)


def test_rest_health_and_404():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/debates/does-not-exist").status_code == 404


def test_rest_start_and_fetch_debate():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    resp = client.post("/debates", json={"topic_id": "S1", "agent_ids": [1, 2], "max_rounds": 1})
    assert resp.status_code == 200
    debate_id = resp.json()["debate_id"]
    assert resp.json()["status"] == "running"

    fetched = client.get(f"/debates/{debate_id}")
    assert fetched.status_code == 200
    assert fetched.json()["debate_id"] == debate_id


def test_rest_bad_agent_returns_400():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    resp = client.post("/debates", json={"topic_id": "S1", "agent_ids": [99]})
    assert resp.status_code == 400


def test_rest_meta_endpoints():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    assert "S1" in client.get("/topics").json()
    agents = client.get("/agents").json()
    assert {a["agent_id"] for a in agents} == {1, 2}
    root = client.get("/")
    assert root.status_code == 200
    assert "12 Angry Agents" in root.text
