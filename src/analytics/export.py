"""Export debate results to JSON and CSV (spec §9 — experimental data).

Pure, side-effect-free serialisers used by both the API export endpoints and the
batch experiment runner. Three flat tabular shapes are offered, each a list of
plain dicts ready for ``csv.DictWriter``:

* ``metrics_round_rows`` — one row per round (the metric time-series, §8).
* ``response_rows``      — one row per agent per round (raw votes/positions).
* ``summary_row``        — one row per debate run (the §9 aggregate unit).
"""

from __future__ import annotations

import csv
import io
import json

from src.analytics.summary import DebateMetrics, compute_metrics
from src.models.debate import DebateState

ROUND_FIELDS = (
    "debate_id",
    "round_num",
    "convergence_index",
    "shannon_entropy",
    "polarization",
    "mean_conviction",
    "votes_probable",
    "votes_improbable",
    "votes_abstention",
    "missing_responses",
)

RESPONSE_FIELDS = (
    "debate_id",
    "round_num",
    "agent_id",
    "vote",
    "conviction_score",
    "position_changed",
    "n_targets",
    "n_citations",
    "served_model",
    "used_fallback",
    "failure_reason",
    "position",
)

SUMMARY_FIELDS = (
    "debate_id",
    "topic_id",
    "configuration",
    "n_rounds",
    "converged",
    "final_convergence_index",
    "final_polarization",
    "final_entropy",
    "most_influential_agent",
    "n_communities",
    "failure_rate",
    "fallback_rate",
)


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _resolve(state: DebateState, metrics: DebateMetrics | None) -> DebateMetrics:
    return metrics if metrics is not None else compute_metrics(state)


def metrics_round_rows(metrics: DebateMetrics) -> list[dict]:
    """One flat row per round — the metric time-series."""
    return [
        {
            "debate_id": metrics.debate_id,
            "round_num": r.round_num,
            "convergence_index": _rounded(r.convergence_index),
            "shannon_entropy": round(r.shannon_entropy, 6),
            "polarization": round(r.polarization, 6),
            "mean_conviction": round(r.mean_conviction, 6),
            "votes_probable": r.votes.get("probable", 0),
            "votes_improbable": r.votes.get("improbable", 0),
            "votes_abstention": r.votes.get("abstention", 0),
            "missing_responses": r.missing_responses,
        }
        for r in metrics.rounds
    ]


def response_rows(state: DebateState) -> list[dict]:
    """One flat row per agent per round — the raw debate record.

    A missing reply keeps its row, with a ``failure_reason`` and no vote or conviction.
    """
    answered = [
        {
            "debate_id": state.debate_id,
            "round_num": rs.round_num,
            "agent_id": resp.agent_id,
            "vote": resp.vote.value,
            "conviction_score": resp.conviction_score,
            "position_changed": resp.position_changed,
            "n_targets": len(resp.target_agents),
            "n_citations": len(resp.rag_citations),
            "served_model": resp.served_model,
            "used_fallback": resp.used_fallback,
            "failure_reason": None,
            "position": resp.position,
        }
        for rs in state.rounds
        for resp in rs.responses
    ]
    missing = [
        {
            "debate_id": state.debate_id,
            "round_num": rs.round_num,
            "agent_id": failure.agent_id,
            "failure_reason": failure.reason,
        }
        for rs in state.rounds
        for failure in rs.failures
    ]
    return sorted(answered + missing, key=lambda r: (r["round_num"], r["agent_id"]))


def summary_row(state: DebateState, metrics: DebateMetrics | None = None) -> dict:
    """One flat row summarising a whole debate run (the §9 aggregate unit)."""
    metrics = _resolve(state, metrics)
    last = metrics.rounds[-1] if metrics.rounds else None
    replies = [r for rs in state.rounds for r in rs.responses]
    missing = sum(len(rs.failures) for rs in state.rounds)
    turns = len(replies) + missing
    return {
        "debate_id": metrics.debate_id,
        "topic_id": state.config.topic_id,
        "configuration": state.config.configuration.value,
        "n_rounds": metrics.n_rounds,
        "converged": metrics.converged,
        "final_convergence_index": _rounded(last.convergence_index) if last else None,
        "final_polarization": round(last.polarization, 6) if last else 0.0,
        "final_entropy": round(last.shannon_entropy, 6) if last else 0.0,
        "most_influential_agent": metrics.most_influential_agent,
        "n_communities": len(metrics.communities),
        "failure_rate": round(missing / turns, 6) if turns else 0.0,
        "fallback_rate": round(sum(r.used_fallback for r in replies) / turns, 6) if turns else 0.0,
    }


def rows_to_csv(rows: list[dict], fieldnames: tuple[str, ...]) -> str:
    """Render rows as a CSV string. Unknown keys are ignored, missing ones blank."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def debate_to_dict(state: DebateState, metrics: DebateMetrics | None = None) -> dict:
    """Full debate as a JSON-ready dict: immutable state + computed metrics."""
    metrics = _resolve(state, metrics)
    return {
        "state": state.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
    }


def debate_to_json(
    state: DebateState, metrics: DebateMetrics | None = None, *, indent: int | None = 2
) -> str:
    """Full debate serialised to a JSON string (UTF-8, non-ASCII preserved)."""
    return json.dumps(debate_to_dict(state, metrics), ensure_ascii=False, indent=indent)


def debate_to_csv(state: DebateState, *, kind: str = "rounds") -> str:
    """Debate as CSV. ``kind='rounds'`` for the metric series, ``'responses'`` for raw."""
    if kind == "rounds":
        return rows_to_csv(metrics_round_rows(compute_metrics(state)), ROUND_FIELDS)
    if kind == "responses":
        return rows_to_csv(response_rows(state), RESPONSE_FIELDS)
    raise ValueError(f"unknown export kind: {kind!r} (expected 'rounds' or 'responses')")
