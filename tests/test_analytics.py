"""Tests for the analytics engine (spec §8): influence graph, polarization, flips."""

from src.analytics import (
    bimodality_coefficient,
    build_influence_graph,
    compute_metrics,
    flip_rate_by_agent,
    influence_centrality,
    most_influential,
)
from src.models.agent_response import AgentResponse, Vote
from src.models.debate import DebateConfig, DebateState, RoundState


def _r(agent_id, conviction, vote, targets=(), *, round_num=0):
    return AgentResponse(
        agent_id=agent_id,
        round=round_num,
        position="p",
        conviction_score=conviction,
        target_agents=list(targets),
        vote=vote,
    )


class TestBimodality:
    def test_consensus_is_low(self):
        # All convictions equal -> no spread -> 0.
        assert bimodality_coefficient([7] * 12) == 0.0

    def test_two_camps_is_high(self):
        # Clear two-camp split (low vs high) -> bimodal -> BC above the 0.555 line.
        values = [1, 1, 1, 1, 1, 1, 10, 10, 10, 10, 10, 10]
        assert bimodality_coefficient(values) > 0.555

    def test_too_few_points(self):
        assert bimodality_coefficient([1, 10]) == 0.0


class TestInfluenceGraph:
    def test_edges_from_citations(self):
        responses = [_r(1, 5, Vote.PROBABLE, targets=[2, 3]), _r(2, 5, Vote.PROBABLE, targets=[1])]
        g = build_influence_graph(responses, [1, 2, 3])
        assert g.number_of_nodes() == 3
        assert g.has_edge(1, 2) and g.has_edge(1, 3) and g.has_edge(2, 1)

    def test_self_citation_ignored(self):
        g = build_influence_graph([_r(1, 5, Vote.PROBABLE, targets=[1, 2])], [1, 2])
        assert not g.has_edge(1, 1)
        assert g.has_edge(1, 2)

    def test_most_cited_is_most_influential(self):
        # Everyone cites agent 3 -> agent 3 should top PageRank.
        responses = [
            _r(1, 5, Vote.PROBABLE, targets=[3]),
            _r(2, 5, Vote.PROBABLE, targets=[3]),
            _r(3, 5, Vote.PROBABLE, targets=[1]),
        ]
        g = build_influence_graph(responses, [1, 2, 3])
        assert most_influential(g) == 3

    def test_empty_graph_centrality(self):
        g = build_influence_graph([], [1, 2])
        cent = influence_centrality(g)
        assert set(cent) == {1, 2}


class TestFlipRate:
    def test_flip_rate_counts_vote_changes(self):
        cfg = DebateConfig(topic_id="S1", question="q")
        state = DebateState(debate_id="d", config=cfg)
        # Agent 1 flips every round, agent 2 stays put.
        state = state.with_round(
            RoundState(round_num=0, responses=(_r(1, 5, Vote.PROBABLE), _r(2, 5, Vote.IMPROBABLE)))
        )
        state = state.with_round(
            RoundState(
                round_num=1,
                responses=(
                    _r(1, 5, Vote.IMPROBABLE, round_num=1),
                    _r(2, 5, Vote.IMPROBABLE, round_num=1),
                ),
            )
        )
        state = state.with_round(
            RoundState(
                round_num=2,
                responses=(
                    _r(1, 5, Vote.PROBABLE, round_num=2),
                    _r(2, 5, Vote.IMPROBABLE, round_num=2),
                ),
            )
        )
        flips = flip_rate_by_agent(state)
        assert flips[1] == 1.0  # changed on both transitions
        assert flips[2] == 0.0  # never changed


class TestComputeMetrics:
    def test_full_bundle(self):
        cfg = DebateConfig(topic_id="S1", question="q")
        state = DebateState(debate_id="dbg", config=cfg)
        r0 = RoundState(
            round_num=0,
            responses=(
                _r(1, 8, Vote.PROBABLE, targets=[3]),
                _r(2, 3, Vote.IMPROBABLE, targets=[3]),
                _r(3, 5, Vote.ABSTENTION),
            ),
        )
        state = state.with_round(r0, converged=False)

        m = compute_metrics(state)

        assert m.debate_id == "dbg"
        assert m.n_rounds == 1
        assert len(m.rounds) == 1
        assert m.rounds[0].votes == {"probable": 1, "improbable": 1, "abstention": 1}
        assert m.most_influential_agent == 3  # cited by both 1 and 2
        assert set(m.centrality) == {1, 2, 3}
