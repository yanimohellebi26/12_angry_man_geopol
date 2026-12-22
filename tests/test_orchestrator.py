"""Orchestrator tests — parallel round, convergence, correction retry (mocked)."""

import json

from src.models.agent_response import NUM_AGENTS, Vote
from src.models.debate import DebateConfig, SystemConfig
from src.orchestrator import DebateOrchestrator
from src.router import RouterError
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


def _garbage_from(*broken: int, vote: str = "probable"):
    """The `broken` agents never return JSON; everyone else votes `vote`."""

    def fn(agent, prompt, i):
        if agent.agent_id in broken:
            return "no json here, just rambling"
        return _resp_json(agent.agent_id, 0, vote)

    return fn


async def test_unreadable_reply_is_missing_not_an_abstention():
    router = FakeRouter(_garbage_from(1))
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    rs = state.rounds[0]
    assert [r.agent_id for r in rs.responses] == list(range(2, NUM_AGENTS + 1))
    assert rs.vote_tally()[Vote.ABSTENTION] == 0
    (failure,) = rs.failures
    assert (failure.agent_id, failure.reason, failure.attempts) == (1, "invalid_response", 2)
    # Agent 1 was called twice (first + correction); others once.
    assert router.calls == NUM_AGENTS + 1


async def test_router_failure_is_recorded_without_a_correction_retry():
    class DownFor2(FakeRouter):
        async def complete(self, agent, prompt, **kwargs):
            if agent.agent_id == 2:
                self.calls += 1
                raise RouterError("all models failed")
            return await super().complete(agent, prompt, **kwargs)

    router = DownFor2(lambda a, p, i: _resp_json(a.agent_id, 0, "probable"))
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(router, _agents(), cfg).run()

    (failure,) = state.rounds[0].failures
    assert (failure.agent_id, failure.reason, failure.attempts) == (2, "router_error", 1)
    assert router.calls == NUM_AGENTS


async def test_one_outage_does_not_block_unanimity():
    # Threshold = every seat (12). One seat is silent, the 11 others agree.
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=3, convergence_threshold=12)
    state = await DebateOrchestrator(FakeRouter(_garbage_from(1)), _agents(), cfg).run()
    assert state.converged is True
    assert state.current_round == 1


async def test_no_consensus_when_most_seats_are_silent():
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1, convergence_threshold=12)
    router = FakeRouter(_garbage_from(*range(1, 8)))  # 5 answers out of 12
    state = await DebateOrchestrator(router, _agents(), cfg).run()
    assert state.converged is False


async def test_missing_reply_is_absent_from_the_next_transcript():
    prompts = []

    def fn(agent, prompt, i):
        prompts.append((agent.agent_id, prompt))
        if agent.agent_id == 1 and "TRANSCRIPT" not in prompt:
            return "garbage"
        return _resp_json(agent.agent_id, 0, "probable" if agent.agent_id < 7 else "improbable")

    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=2)
    await DebateOrchestrator(FakeRouter(fn), _agents(), cfg).run()
    transcript = next(p for a, p in prompts if a == 2 and "TRANSCRIPT" in p)
    assert "Agent 3:" in transcript
    assert "Agent 1:" not in transcript


async def test_fixed_number_of_rounds_ignores_convergence():
    router = FakeRouter(lambda a, p, i: _resp_json(a.agent_id, 0, "probable"))
    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=3, stop_on_convergence=False)
    state = await DebateOrchestrator(router, _agents(), cfg).run()
    assert state.current_round == 3
    assert state.converged is True


async def test_reply_records_the_model_that_served_it():
    class Fallback(FakeRouter):
        async def complete(self, agent, prompt, **kwargs):
            result = await super().complete(agent, prompt, **kwargs)
            if agent.agent_id == 1:
                return result.model_copy(update={"model": "backup/model", "used_fallback": True})
            return result

    # The LLM cannot claim to be another model: the key is dropped from its JSON.
    def fn(agent, prompt, i):
        reply = json.loads(_resp_json(agent.agent_id, 0, "probable"))
        return json.dumps(reply | {"served_model": "made-up"})

    cfg = DebateConfig(topic_id="S1", question="WW3?", max_rounds=1)
    state = await DebateOrchestrator(Fallback(fn), _agents(), cfg).run()
    by_id = {r.agent_id: r for r in state.rounds[0].responses}
    assert (by_id[1].served_model, by_id[1].used_fallback) == ("backup/model", True)
    assert (by_id[2].served_model, by_id[2].used_fallback) == ("fake", False)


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
    assert by_id[1].vote.value == "probable"  # recovered
    assert state.rounds[0].failures == ()
