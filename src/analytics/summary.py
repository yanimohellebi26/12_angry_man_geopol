"""Aggregate per-debate metrics from a DebateState (spec §8).

Combines the per-round scalar metrics (convergence, entropy, polarization,
vote tally) with the cumulative influence graph and per-agent flip rates into
one structured, serialisable result.
"""

from __future__ import annotations

from itertools import pairwise

from pydantic import BaseModel, ConfigDict

from src.analytics.influence import (
    build_influence_graph,
    detect_communities,
    influence_centrality,
    most_influential,
)
from src.analytics.metrics import bimodality_coefficient, convergence_index, shannon_entropy
from src.models.agent_response import Vote
from src.models.debate import DebateState


class RoundMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    round_num: int
    convergence_index: float
    shannon_entropy: float
    polarization: float
    votes: dict[str, int]
    mean_conviction: float


class DebateMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    debate_id: str
    n_rounds: int
    converged: bool
    rounds: tuple[RoundMetrics, ...]
    flip_rate: dict[int, float]
    centrality: dict[int, dict[str, float]]
    communities: tuple[tuple[int, ...], ...]
    most_influential_agent: int | None


def flip_rate_by_agent(state: DebateState) -> dict[int, float]:
    """TF_i = vote changes across consecutive rounds / number of transitions."""
    if state.current_round < 2:
        return {r.agent_id: 0.0 for r in state.rounds[0].responses} if state.rounds else {}

    votes_by_agent: dict[int, list[Vote]] = {}
    for rs in state.rounds:
        for r in rs.responses:
            votes_by_agent.setdefault(r.agent_id, []).append(r.vote)

    transitions = state.current_round - 1
    return {
        agent_id: sum(a != b for a, b in pairwise(votes)) / transitions
        for agent_id, votes in votes_by_agent.items()
    }


def compute_metrics(state: DebateState) -> DebateMetrics:
    """Full metric bundle for one debate."""
    v0 = state.rounds[0].conviction_vector() if state.rounds else ()

    round_metrics: list[RoundMetrics] = []
    for rs in state.rounds:
        vt = rs.conviction_vector()
        tally = rs.vote_tally()
        round_metrics.append(
            RoundMetrics(
                round_num=rs.round_num,
                convergence_index=convergence_index(v0, vt) if v0 else 0.0,
                shannon_entropy=shannon_entropy(vt),
                polarization=bimodality_coefficient(vt),
                votes={v.value: c for v, c in tally.items()},
                mean_conviction=(sum(vt) / len(vt)) if vt else 0.0,
            )
        )

    all_responses = [r for rs in state.rounds for r in rs.responses]
    agent_ids = sorted({r.agent_id for r in all_responses})
    graph = build_influence_graph(all_responses, agent_ids)

    return DebateMetrics(
        debate_id=state.debate_id,
        n_rounds=state.current_round,
        converged=state.converged,
        rounds=tuple(round_metrics),
        flip_rate=flip_rate_by_agent(state),
        centrality=influence_centrality(graph),
        communities=tuple(tuple(sorted(c)) for c in detect_communities(graph)),
        most_influential_agent=most_influential(graph),
    )
