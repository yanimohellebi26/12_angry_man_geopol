"""Robust extraction of a strict AgentResponse from messy LLM output (spec §7.2).

Small/reasoning models break JSON in predictable ways:
  - Qwen3 etc. wrap reasoning in <think>...</think>
  - many models fence output in ```json ... ```
  - some add prose before/after the object, or extra keys

This module strips that noise, isolates the JSON object, drops unknown keys, and
forces the known agent_id/round (models routinely get those wrong) before
validating against the Pydantic schema.
"""

from __future__ import annotations

import json
import re

from src.models.agent_response import AgentResponse

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

# Keys the AgentResponse schema accepts (extra keys are forbidden by the model).
_ALLOWED_KEYS = {
    "agent_id",
    "round",
    "position",
    "conviction_score",
    "target_agents",
    "arguments",
    "rag_citations",
    "vote",
    "position_changed",
    "change_reason",
}


def extract_json_object(raw: str) -> dict:
    """Pull the first JSON object out of `raw`, tolerating think tags / fences / prose."""
    if not raw or not raw.strip():
        raise ValueError("empty model response")

    text = _THINK_RE.sub("", raw)
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found in response")

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("parsed JSON is not an object")
    return data


def parse_agent_response(raw: str, *, agent_id: int, round_num: int) -> AgentResponse:
    """Extract + validate. Forces agent_id/round; drops unknown keys.

    Raises ValueError (bad/empty/no-object) or pydantic ValidationError (schema).
    """
    data = {k: v for k, v in extract_json_object(raw).items() if k in _ALLOWED_KEYS}
    data["agent_id"] = agent_id
    data["round"] = round_num
    return AgentResponse(**data)
