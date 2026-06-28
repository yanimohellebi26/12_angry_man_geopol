"""Influence-graph analytics (spec §8.4).

Nodes = agents, directed edges = cross-citations: an edge i->j means agent i
reacted to / cited agent j (from AgentResponse.target_agents). A frequently
targeted agent is influential, so centrality on this graph answers "who drives
the debate?".
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import networkx as nx

from src.models.agent_response import AgentResponse


def build_influence_graph(
    responses: Iterable[AgentResponse], agent_ids: Sequence[int] | None = None
) -> nx.DiGraph:
    """Weighted directed citation graph. Edge i->j weighted by how often i cited j."""
    graph: nx.DiGraph = nx.DiGraph()
    responses = list(responses)
    nodes = agent_ids if agent_ids is not None else {r.agent_id for r in responses}
    graph.add_nodes_from(nodes)
    for r in responses:
        for target in r.target_agents:
            if target == r.agent_id:
                continue  # ignore self-citation
            if graph.has_edge(r.agent_id, target):
                graph[r.agent_id][target]["weight"] += 1
            else:
                graph.add_edge(r.agent_id, target, weight=1)
    return graph


def influence_centrality(graph: nx.DiGraph) -> dict[int, dict[str, float]]:
    """Per-agent centralities. Robust to empty/edge-less graphs."""
    nodes = list(graph.nodes())
    if not nodes:
        return {}

    pagerank = (
        nx.pagerank(graph, weight="weight")
        if graph.number_of_edges()
        else dict.fromkeys(nodes, 1.0 / len(nodes))
    )
    betweenness = nx.betweenness_centrality(graph, weight="weight")
    in_deg = dict(graph.in_degree(weight="weight"))
    try:
        eigen = nx.eigenvector_centrality(graph, weight="weight", max_iter=1000)
    except (nx.PowerIterationFailedConvergence, nx.NetworkXException):
        eigen = dict.fromkeys(nodes, 0.0)

    return {
        node: {
            "pagerank": float(pagerank.get(node, 0.0)),
            "betweenness": float(betweenness.get(node, 0.0)),
            "in_citations": float(in_deg.get(node, 0.0)),
            "eigenvector": float(eigen.get(node, 0.0)),
        }
        for node in nodes
    }


def detect_communities(graph: nx.DiGraph) -> list[set[int]]:
    """Louvain communities on the undirected projection (which camps emerge?)."""
    if graph.number_of_edges() == 0:
        return [set(graph.nodes())] if graph.number_of_nodes() else []
    undirected = graph.to_undirected()
    return [set(c) for c in nx.community.louvain_communities(undirected, weight="weight", seed=42)]


def most_influential(graph: nx.DiGraph) -> int | None:
    """Agent id with the highest PageRank (or None if no agents)."""
    centrality = influence_centrality(graph)
    if not centrality:
        return None
    return max(centrality, key=lambda a: centrality[a]["pagerank"])
