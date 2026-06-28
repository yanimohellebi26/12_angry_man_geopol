"""Analytics engine — opinion-dynamics metrics (spec §8)."""

from src.analytics.influence import (
    build_influence_graph,
    detect_communities,
    influence_centrality,
    most_influential,
)
from src.analytics.metrics import (
    bimodality_coefficient,
    convergence_index,
    shannon_entropy,
)
from src.analytics.summary import DebateMetrics, RoundMetrics, compute_metrics, flip_rate_by_agent

__all__ = [
    "DebateMetrics",
    "RoundMetrics",
    "bimodality_coefficient",
    "build_influence_graph",
    "compute_metrics",
    "convergence_index",
    "detect_communities",
    "flip_rate_by_agent",
    "influence_centrality",
    "most_influential",
    "shannon_entropy",
]
