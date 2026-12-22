"""Static replay bundle for the dashboard (no backend, no API key).

The dashboard can replay recorded debates round by round from plain JSON files,
so it can be hosted as a static site. A bundle is:

* one ``<debate_id>.json`` per debate — the exact export format
  (:func:`src.analytics.export.debate_to_dict`: ``{"state", "metrics"}``);
* ``index.json`` — the list shown in the picker plus the agent archetypes.

Inputs are the per-run files written by ``scripts/run_experiment.py`` or the
API's ``/debates/{id}/export.json``; they are validated against the schemas so
a malformed recording cannot reach the public demo.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.analytics.export import debate_to_dict
from src.models.debate import DebateState, SystemConfig

INDEX_FILE = "index.json"


def load_export(payload: dict) -> DebateState:
    """Validate one debate export (``{"state": ..., "metrics": ...}``) and return its state."""
    if "state" not in payload:
        raise ValueError("not a debate export: missing 'state'")
    state = DebateState.model_validate(payload["state"])
    if not state.rounds:
        raise ValueError(f"debate {state.debate_id} has no rounds")
    return state


def _entry(state: DebateState, models: dict[str, str] | None) -> dict:
    entry = {
        "debate_id": state.debate_id,
        "file": f"{state.debate_id}.json",
        "topic_id": state.config.topic_id,
        "question": state.config.question,
        "configuration": state.config.configuration.value,
        "n_agents": len(state.rounds[0].responses) + len(state.rounds[0].failures),
        "n_rounds": state.current_round,
        "converged": state.converged,
    }
    # The models that answered; recordings older than `served_model` only know the seats.
    served = {r.served_model for rs in state.rounds for r in rs.responses if r.served_model}
    names = served or set((models or {}).values())
    if names:
        entry["models"] = sorted(names)
    return entry


def build_replay_bundle(
    exports: Iterable[dict], agents: Sequence[SystemConfig]
) -> dict[str, dict]:
    """Map output file name -> JSON content for a static replay bundle.

    Debates are sorted by (configuration, topic, id); duplicate ids are rejected.
    Metrics are always recomputed from the replies, so an old recording never shows
    figures computed with an old definition. An optional ``models`` map (agent id ->
    planned model, written by ``run_experiment.py``) is kept, and the models that
    answered are listed in the index so the demo says who played.
    """
    debates: dict[str, dict] = {}
    entries: list[dict] = []
    for payload in exports:
        state = load_export(payload)
        if state.debate_id in debates:
            raise ValueError(f"duplicate debate_id {state.debate_id!r}")
        models = payload.get("models") or None
        debates[state.debate_id] = debate_to_dict(state) | (
            {"models": models} if models else {}
        )
        entries.append(_entry(state, models))

    entries.sort(key=lambda e: (e["configuration"], e["topic_id"], e["debate_id"]))
    index = {
        "debates": entries,
        "agents": {
            str(a.agent_id): {"agent_id": a.agent_id, "archetype": a.archetype}
            for a in sorted(agents, key=lambda a: a.agent_id)
        },
    }
    return {INDEX_FILE: index} | {e["file"]: debates[e["debate_id"]] for e in entries}
