"""Tests for robust JSON extraction from messy LLM output (spec §7.2)."""

import json

import pytest
from src.models.agent_response import Vote
from src.orchestrator.json_extract import extract_json_object, parse_agent_response

_VALID = {
    "agent_id": 9,
    "round": 1,
    "position": "Escalade probable",
    "conviction_score": 7,
    "target_agents": [1, 5],
    "arguments": ["Tensions OTAN-Russie"],
    "rag_citations": [],
    "vote": "probable",
    "position_changed": False,
    "change_reason": None,
}


def _json(d: dict) -> str:
    return json.dumps(d)


class TestExtractJsonObject:
    def test_plain_object(self):
        assert extract_json_object(_json(_VALID))["conviction_score"] == 7

    def test_strips_think_block(self):
        raw = "<think>let me reason about this...</think>\n" + _json(_VALID)
        assert extract_json_object(raw)["vote"] == "probable"

    def test_strips_markdown_fence(self):
        raw = "```json\n" + _json(_VALID) + "\n```"
        assert extract_json_object(raw)["agent_id"] == 9

    def test_strips_surrounding_prose(self):
        raw = "Voici ma reponse:\n" + _json(_VALID) + "\nVoila."
        assert extract_json_object(raw)["position"].startswith("Escalade")

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            extract_json_object("   ")

    def test_no_object_raises(self):
        with pytest.raises(ValueError):
            extract_json_object("<think>just thinking, no json</think>")

    def test_malformed_json_raises(self):
        with pytest.raises(ValueError):
            extract_json_object("{ not valid json, }")


class TestParseAgentResponse:
    def test_forces_agent_id_and_round(self):
        # Model claims wrong ids; parser overrides with the known values.
        bad_ids = {**_VALID, "agent_id": 99, "round": 42}
        resp = parse_agent_response(_json(bad_ids), agent_id=9, round_num=1)
        assert resp.agent_id == 9
        assert resp.round == 1

    def test_drops_unknown_keys(self):
        with_extra = {**_VALID, "confidence": "high", "notes": "ignore me"}
        resp = parse_agent_response(_json(with_extra), agent_id=9, round_num=1)
        assert resp.vote is Vote.PROBABLE

    def test_qwen_style_think_then_fenced_json(self):
        raw = "<think>reasoning...</think>\n```json\n" + _json(_VALID) + "\n```"
        resp = parse_agent_response(raw, agent_id=9, round_num=1)
        assert resp.conviction_score == 7

    def test_invalid_vote_raises(self):
        bad = {**_VALID, "vote": "maybe"}
        with pytest.raises(Exception):  # noqa: B017 - ValueError or ValidationError
            parse_agent_response(_json(bad), agent_id=9, round_num=1)
