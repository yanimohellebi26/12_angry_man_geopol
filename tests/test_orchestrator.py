"""Orchestrator tests — parallel round, convergence, correction retry (mocked)."""

import json

from src.models.agent_response import NUM_AGENTS
from src.models.debate import DebateConfig, SystemConfig
from src.orchestrator import DebateOrchestrator
from src.router.base import CompletionResult


def _agents(n: int = NUM_AGENTS) -> list[SystemConfig]:
    return [
        SystemConfig(
            agent_id=i,
            archetype=f"Agent {i}",
            provider="fake",
            model="fake/model",
            is_local=False,
            fallback_model=None,
            system_prompt=f"persona {i}",
        )
        for i in range(1, n + 1)
    ]


def _resp_json(agent_id: int, round_num: int, vote: str) -> str:
    return json.dumps(
        {
            "agent_id": agent_id,
            "round": round_num,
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


class FakeRouter:
    """Stub LLMRouter; `content_fn(agent, prompt, call_index)` returns raw content."""

    def __init__(self, content_fn):
        self._fn = content_fn
        self.calls = 0

    async def complete(self, agent, prompt, *, temperature, max_tokens, json_mode=True):
        idx = self.calls
        self.calls += 1
        return CompletionResult(
            agent_id=agent.agent_id, model="fake", content=self._fn(agent, prompt, idx)
        )


async def test_round_runs_all_agents_in_parallel():
    router = FakeRouter(lambda a, p, i: _resp_json(a.agent_id, 0, "abstention"))
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    assert state.current_round == 1
    assert len(state.rounds[0].responses) == NUM_AGENTS
    assert router.calls == NUM_AGENTS


async def test_converges_and_stops_early():
    # All 12 vote "probable" -> threshold 10 met at round 0 -> debate ends in 1 round.
    router = FakeRouter(lambda a, p, i: _resp_json(a.agent_id, 0, "probable"))
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=10, convergence_threshold=10)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    assert state.converged is True
    assert state.current_round == 1  # stopped early


async def test_no_convergence_runs_all_rounds():
    # 6 probable / 6 improbable -> never reaches 10 -> runs the full max_rounds.
    def split(agent, prompt, i):
        vote = "probable" if agent.agent_id <= 6 else "improbable"
        return _resp_json(agent.agent_id, 0, vote)

    router = FakeRouter(split)
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=3, convergence_threshold=10)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    assert state.converged is False
    assert state.current_round == 3


async def test_correction_retry_then_default_abstention():
    # Agent 1 always returns garbage -> after 2 attempts, safe abstention default.
    def fn(agent, prompt, i):
        if agent.agent_id == 1:
            return "no json here, just rambling"
        return _resp_json(agent.agent_id, 0, "probable")

    router = FakeRouter(fn)
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    by_id = {r.agent_id: r for r in state.rounds[0].responses}
    assert by_id[1].position == "(reponse illisible)"
    assert by_id[1].vote.value == "abstention"
    # Agent 1 was called twice (first + correction); others once.
    assert router.calls == NUM_AGENTS + 1


async def test_recovers_on_correction_retry():
    # Agent 1 fails first call, succeeds on the correction retry.
    state_seen = {"agent1_calls": 0}

    def fn(agent, prompt, i):
        if agent.agent_id == 1:
            state_seen["agent1_calls"] += 1
            if state_seen["agent1_calls"] == 1:
                return "garbage"
        return _resp_json(agent.agent_id, 0, "probable")

    router = FakeRouter(fn)
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    by_id = {r.agent_id: r for r in state.rounds[0].responses}
    assert by_id[1].vote.value == "probable"  # recovered, not the abstention default
