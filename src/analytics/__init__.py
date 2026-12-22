"""Analytics engine — opinion-dynamics metrics (spec §8)."""

from src.analytics.experiment import (
    ConfigAggregate,
    aggregate_runs,
    aggregates_to_markdown,
)
from src.analytics.export import (
    debate_to_csv,
    debate_to_dict,
    debate_to_json,
    metrics_round_rows,
    response_rows,
    summary_row,
)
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
from src.analytics.summary import DebateMetrics, RoundMetrics, compute_metrics, flip_rate_by_agent

__all__ = [
    "ConfigAggregate",
    "DebateMetrics",
    "RoundMetrics",
    "aggregate_runs",
    "aggregates_to_markdown",
    "build_influence_graph",
    "compute_metrics",
    "convergence_index",
    "debate_to_csv",
    "debate_to_dict",
    "debate_to_json",
    "detect_communities",
    "flip_rate_by_agent",
    "influence_centrality",
    "metrics_round_rows",
    "most_influential",
    "polarization",
    "response_rows",
    "shannon_entropy",
    "signed_opinion",
    "summary_row",
]
