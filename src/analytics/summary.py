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
from src.analytics.metrics import (
    convergence_index,
    polarization,
    shannon_entropy,
    signed_opinion,
)
from src.models.agent_response import Vote
from src.models.debate import DebateState


class RoundMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    round_num: int
    convergence_index: float | None  # None: fewer than 2 agents answered both rounds
    shannon_entropy: float
    polarization: float
    votes: dict[str, int]
    mean_conviction: float
    missing_responses: int = 0


class DebateMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    debate_id: str
    n_rounds: int
    converged: bool
    rounds: tuple[RoundMetrics, ...]
    flip_rate: dict[int, float | None]
    centrality: dict[int, dict[str, float]]
    communities: tuple[tuple[int, ...], ...]
    most_influential_agent: int | None


def flip_rate_by_agent(state: DebateState) -> dict[int, float | None]:
    """TF_i = vote changes / transitions between two consecutive rounds the agent answered.

    None when the agent never answered two rounds in a row of a multi-round debate.
    """
    if state.current_round < 2:
        return {r.agent_id: 0.0 for r in state.rounds[0].responses} if state.rounds else {}

    votes_by_agent: dict[int, list[tuple[int, Vote]]] = {}
    for rs in state.rounds:
        for r in rs.responses:
            votes_by_agent.setdefault(r.agent_id, []).append((rs.round_num, r.vote))

    rates: dict[int, float | None] = {}
    for agent_id, votes in votes_by_agent.items():
        changes = [a[1] != b[1] for a, b in pairwise(votes) if b[0] == a[0] + 1]
        rates[agent_id] = sum(changes) / len(changes) if changes else None
    return rates


def compute_metrics(state: DebateState) -> DebateMetrics:
    """Full metric bundle for one debate. Missing replies are left out, never imputed."""
    first = {r.agent_id: signed_opinion(r) for r in state.rounds[0].responses} if state.rounds else {}

    round_metrics: list[RoundMetrics] = []
    for rs in state.rounds:
        convictions = rs.conviction_vector()
        tally = rs.vote_tally()
        # Compare the same agents at both ends, or a missing reply would look like movement.
        now = {r.agent_id: signed_opinion(r) for r in rs.responses}
        both = sorted(first.keys() & now.keys())
        round_metrics.append(
            RoundMetrics(
                round_num=rs.round_num,
                convergence_index=(
                    convergence_index([first[i] for i in both], [now[i] for i in both])
                    if len(both) >= 2
                    else None
                ),
                shannon_entropy=shannon_entropy(convictions),
                polarization=polarization(list(now.values())),
                votes={v.value: c for v, c in tally.items()},
                mean_conviction=(sum(convictions) / len(convictions)) if convictions else 0.0,
                missing_responses=len(rs.failures),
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
