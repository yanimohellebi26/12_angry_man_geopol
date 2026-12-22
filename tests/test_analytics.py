"""Tests for the analytics engine (spec §8): influence graph, polarization, flips."""

import pytest
from src.analytics import (
    build_influence_graph,
    compute_metrics,
    flip_rate_by_agent,
    influence_centrality,
    most_influential,
    polarization,
    signed_opinion,
)
from src.models.agent_response import AgentResponse, Vote
from src.models.debate import AgentFailure, DebateConfig, DebateState, RoundState


def _r(agent_id, conviction, vote, targets=(), *, round_num=0):
    return AgentResponse(
        agent_id=agent_id,
        round=round_num,
        position="p",
        conviction_score=conviction,
        target_agents=list(targets),
        vote=vote,
    )


class TestPolarization:
    def test_same_vote_is_zero_whatever_the_convictions(self):
        # The former metric gave 0.59 to a debate that agreed 12 to 0 (A_S1_r0, June 2026).
        assert polarization([7] * 12) == 0.0
        assert polarization([-c for c in (1, 3, 4, 5, 6, 7, 8, 9, 10, 10, 2, 1)]) == 0.0

    @pytest.mark.parametrize("conviction", [1, 5, 10])
    def test_even_split_at_equal_conviction_is_the_maximum(self, conviction):
        assert polarization([conviction] * 6 + [-conviction] * 6) == 1.0

    def test_grows_with_the_size_of_the_minority(self):
        values = [polarization([8] * (12 - k) + [-8] * k) for k in range(7)]
        assert values == pytest.approx([k / 6 for k in range(7)])

    def test_is_symmetric(self):
        opinions = [9, 8, 8, -3, -7, 0]
        assert polarization(opinions) == polarization([-s for s in opinions])

    def test_abstentions_lower_it_in_proportion(self):
        # One against one, ten abstentions: not a polarized group.
        assert polarization([8, -8] + [0] * 10) == pytest.approx(2 / 12)

    def test_no_camp_or_nobody(self):
        assert polarization([0] * 12) == 0.0
        assert polarization([]) == 0.0


class TestSignedOpinion:
    def test_vote_gives_the_sign(self):
        assert signed_opinion(_r(1, 8, Vote.PROBABLE)) == 8
        assert signed_opinion(_r(1, 8, Vote.IMPROBABLE)) == -8
        assert signed_opinion(_r(1, 8, Vote.ABSTENTION)) == 0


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


class TestMetricsUseTheVote:
    """Convictions never move; only the votes do."""

    def _debate(self, *rounds: tuple[int, ...]):
        state = DebateState(debate_id="d", config=DebateConfig(topic_id="S1", question="q"))
        for n, signs in enumerate(rounds):
            responses = tuple(
                _r(i, 8, Vote.PROBABLE if s > 0 else Vote.IMPROBABLE, round_num=n)
                for i, s in enumerate(signs, start=1)
            )
            state = state.with_round(RoundState(round_num=n, responses=responses))
        return compute_metrics(state)

    def test_agreement_is_convergence(self):
        m = self._debate((1, 1, -1, -1), (1, 1, 1, 1))
        assert [r.polarization for r in m.rounds] == [1.0, 0.0]
        assert [r.convergence_index for r in m.rounds] == [0.0, 1.0]

    def test_split_is_divergence(self):
        m = self._debate((1, 1, 1, -1), (1, 1, -1, -1))
        assert m.rounds[1].convergence_index < 0
        assert m.rounds[1].polarization > m.rounds[0].polarization

    def test_convergence_compares_the_agents_present_in_both_rounds(self):
        # Agent 4 (the only dissenter) is silent in round 1: that is not convergence.
        state = DebateState(debate_id="d", config=DebateConfig(topic_id="S1", question="q"))
        votes = [(1, 9), (2, 5), (3, 7)]
        r0 = tuple(_r(i, c, Vote.PROBABLE) for i, c in votes)
        state = state.with_round(
            RoundState(round_num=0, responses=(*r0, _r(4, 9, Vote.IMPROBABLE)))
        )
        r1 = tuple(_r(i, c, Vote.PROBABLE, round_num=1) for i, c in votes)
        gone = AgentFailure(agent_id=4, round=1, reason="router_error", attempts=1)
        state = state.with_round(RoundState(round_num=1, responses=r1, failures=(gone,)))
        assert compute_metrics(state).rounds[1].convergence_index == 0.0

    def test_convergence_is_undefined_with_fewer_than_two_agents(self):
        state = DebateState(debate_id="d", config=DebateConfig(topic_id="S1", question="q"))
        state = state.with_round(RoundState(round_num=0, responses=(_r(1, 8, Vote.PROBABLE),)))
        assert compute_metrics(state).rounds[0].convergence_index is None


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
        # +8 against -3, one abstention out of three.
        assert m.rounds[0].polarization == pytest.approx(2 * 3 / 11 * 2 / 3)
