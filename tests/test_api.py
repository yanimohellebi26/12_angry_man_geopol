"""API tests — service lifecycle, pub/sub, REST endpoints (mocked router)."""

import json
import re

import pytest
from fastapi.testclient import TestClient
from src.api import DebateService, create_app
from src.api.schemas import DebateStatus
from src.models.debate import SystemConfig
from src.router import RouterError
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


class DownRouter(FakeRouter):
    """Every provider is down once `answers` calls have been served."""

    def __init__(self, answers: int = 0):
        super().__init__(_vote_content("probable"))
        self._left = answers

    async def complete(self, agent, prompt, **kwargs):
        if self._left == 0:
            raise RouterError("all models failed")
        self._left -= 1
        return await super().complete(agent, prompt, **kwargs)


async def test_debate_without_any_answer_is_failed():
    svc = DebateService(DownRouter(), _agents(2))
    debate_id = await svc.start_debate(topic_id="S1", agent_ids=[1, 2], max_rounds=3)
    queue = svc.subscribe(debate_id)
    await svc.get(debate_id).task

    rec = svc.get(debate_id)
    assert rec.status is DebateStatus.FAILED
    assert rec.error == "no agent answered in round 1"
    assert rec.state.current_round == 1  # stopped at once
    assert queue.get_nowait()["type"] == "error"
    assert queue.empty()


async def test_debate_fails_when_every_provider_goes_down_midway():
    # Threshold 3 for 2 agents: no convergence, so a second round is played.
    svc = DebateService(DownRouter(answers=2), _agents(2))
    debate_id = await svc.start_debate(
        topic_id="S1", agent_ids=[1, 2], max_rounds=3, convergence_threshold=3
    )
    await svc.get(debate_id).task
    assert svc.get(debate_id).status is DebateStatus.FAILED
    assert svc.get(debate_id).error == "no agent answered in round 2"


async def test_debate_with_one_missing_agent_still_completes():
    svc = DebateService(DownRouter(answers=1), _agents(2))
    debate_id = await svc.start_debate(topic_id="S1", agent_ids=[1, 2], max_rounds=1)
    await svc.get(debate_id).task
    rec = svc.get(debate_id)
    assert rec.status is DebateStatus.COMPLETED
    assert len(rec.state.rounds[0].failures) == 1


def test_websocket_opened_after_a_failure_reports_it_and_closes():
    with TestClient(create_app(DebateService(DownRouter(), _agents(2)))) as client:
        debate_id = client.post(
            "/debates", json={"topic_id": "S1", "agent_ids": [1, 2], "max_rounds": 1}
        ).json()["debate_id"]
        for _ in range(50):
            body = client.get(f"/debates/{debate_id}").json()
            if body["status"] != "running":
                break
        assert (body["status"], body["error"]) == ("failed", "no agent answered in round 1")
        with client.websocket_connect(f"/ws/debates/{debate_id}") as ws:
            assert ws.receive_json()["type"] == "state"
            assert ws.receive_json() == {
                "type": "error", "debate_id": debate_id, "error": "no agent answered in round 1",
            }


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


def _completed_client_and_id():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    debate_id = client.post(
        "/debates", json={"topic_id": "S1", "agent_ids": [1, 2], "max_rounds": 1}
    ).json()["debate_id"]
    # The debate runs as a background task; each TestClient request drives the loop.
    # Poll the status until it completes so the state is available for export.
    for _ in range(50):
        if client.get(f"/debates/{debate_id}").json()["status"] == "completed":
            break
    return client, debate_id


def test_export_json_endpoint():
    client, debate_id = _completed_client_and_id()
    resp = client.get(f"/debates/{debate_id}/export.json")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert "attachment" in resp.headers["content-disposition"]
    payload = resp.json()
    assert payload["state"]["debate_id"] == debate_id
    assert payload["metrics"]["n_rounds"] == 1


def test_export_csv_endpoint():
    client, debate_id = _completed_client_and_id()
    resp = client.get(f"/debates/{debate_id}/export.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    lines = resp.text.strip().splitlines()
    assert lines[0].startswith("debate_id,round_num")
    assert len(lines) == 2  # header + one round


def test_export_csv_responses_kind():
    client, debate_id = _completed_client_and_id()
    resp = client.get(f"/debates/{debate_id}/export.csv", params={"kind": "responses"})
    assert resp.status_code == 200
    assert len(resp.text.strip().splitlines()) == 3  # header + 2 agents


def test_export_bad_kind_returns_400():
    client, debate_id = _completed_client_and_id()
    assert client.get(f"/debates/{debate_id}/export.csv", params={"kind": "x"}).status_code == 400


def test_export_unknown_debate_404():
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    assert client.get("/debates/nope/export.json").status_code == 404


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


@pytest.mark.parametrize(("url", "lang"), [("/", "fr"), ("/en.html", "en")])
def test_dashboard_is_served_in_live_mode_with_its_files(url, lang):
    client = TestClient(
        create_app(DebateService(FakeRouter(_vote_content("probable")), _agents(2)))
    )
    page = client.get(url).text
    assert f'<html lang="{lang}" data-mode="live">' in page
    linked = re.findall(r'(?:src|href)="(assets/[^"]+)"', page)
    assert linked
    for path in [*linked, "assets/polar-map.svg", "replays/index.json"]:
        assert client.get(f"/{path}").status_code == 200, path
