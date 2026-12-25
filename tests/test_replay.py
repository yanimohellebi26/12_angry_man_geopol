"""Tests for the static replay bundle consumed by the dashboard's replay mode."""

import hashlib
import json
from pathlib import Path

import pytest
from src.analytics.export import debate_to_dict
from src.analytics.replay import INDEX_FILE, build_replay_bundle, load_export
from src.models.agent_response import AgentResponse, Vote
from src.models.debate import Configuration, DebateConfig, DebateState, RoundState, SystemConfig


def _r(agent_id, conviction, vote, *, round_num=0, targets=()):
    return AgentResponse(
        agent_id=agent_id,
        round=round_num,
        position=f"position {agent_id}",
        conviction_score=conviction,
        target_agents=list(targets),
        vote=vote,
    )


def _state(debate_id: str, topic: str = "S1", config=Configuration.B_HETEROGENEOUS):
    cfg = DebateConfig(topic_id=topic, question=f"{topic}?", configuration=config)
    state = DebateState(debate_id=debate_id, config=cfg)
    state = state.with_round(
        RoundState(
            round_num=0,
            responses=(_r(1, 8, Vote.PROBABLE, targets=[2]), _r(2, 3, Vote.IMPROBABLE)),
        )
    )
    return state.with_round(
        RoundState(
            round_num=1,
            responses=(
                _r(1, 7, Vote.PROBABLE, round_num=1),
                _r(2, 6, Vote.PROBABLE, round_num=1),
            ),
        ),
        converged=True,
    )


AGENTS = [
    SystemConfig(agent_id=i, archetype=f"Agent {i}", provider="p", model="m", system_prompt="s")
    for i in (2, 1)
]


def test_bundle_has_index_and_one_file_per_debate():
    bundle = build_replay_bundle(
        [debate_to_dict(_state("b1")), debate_to_dict(_state("a1", config=Configuration.A_HOMOGENEOUS))],
        AGENTS,
    )
    assert set(bundle) == {INDEX_FILE, "a1.json", "b1.json"}
    index = bundle[INDEX_FILE]
    # sorted by configuration first
    assert [d["debate_id"] for d in index["debates"]] == ["a1", "b1"]
    entry = index["debates"][1]
    assert entry == {
        "debate_id": "b1",
        "file": "b1.json",
        "topic_id": "S1",
        "question": "S1?",
        "configuration": "B",
        "n_agents": 2,
        "n_rounds": 2,
        "converged": True,
    }
    assert list(index["agents"]) == ["1", "2"]
    assert index["agents"]["1"] == {"agent_id": 1, "archetype": "Agent 1"}


def test_debate_files_keep_export_format_and_are_json_serialisable():
    export = debate_to_dict(_state("b1"))
    bundle = build_replay_bundle([export], AGENTS)
    assert bundle["b1.json"] == export
    json.dumps(bundle)  # what the CLI writes


def test_metrics_are_always_recomputed_from_the_replies():
    expected = debate_to_dict(_state("b1"))["metrics"]
    stale = debate_to_dict(_state("b1"))
    stale["metrics"]["rounds"][-1]["polarization"] = 0.99  # e.g. an older definition
    bare = {"state": stale["state"]}
    for export in (stale, bare):
        assert build_replay_bundle([export], AGENTS)["b1.json"]["metrics"] == expected


def test_recording_older_than_the_new_fields_still_loads():
    # Shape of the December 14 recordings: no vote definitions, failures or served model.
    export = debate_to_dict(_state("b1"))
    for key in ("vote_probable", "vote_improbable", "stop_on_convergence"):
        del export["state"]["config"][key]
    for rs in export["state"]["rounds"]:
        del rs["failures"]
        for reply in rs["responses"]:
            del reply["served_model"], reply["used_fallback"]
    assert load_export(export) == _state("b1")


def test_index_lists_the_models_that_answered_not_the_planned_ones():
    export = debate_to_dict(_state("b1")) | {"models": {"1": "a/planned", "2": "b/planned"}}
    for rs in export["state"]["rounds"]:
        rs["responses"][0]["served_model"] = "a/planned"
        rs["responses"][1] |= {"served_model": "c/backup", "used_fallback": True}
    index = build_replay_bundle([export], AGENTS)[INDEX_FILE]
    assert index["debates"][0]["models"] == ["a/planned", "c/backup"]


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="missing 'state'"):
        load_export({"metrics": {}})
    empty = DebateState(debate_id="e", config=DebateConfig(topic_id="S1", question="q"))
    with pytest.raises(ValueError, match="no rounds"):
        load_export({"state": empty.model_dump(mode="json")})
    dup = debate_to_dict(_state("b1"))
    with pytest.raises(ValueError, match="duplicate"):
        build_replay_bundle([dup, dup], AGENTS)


def test_models_map_is_kept_and_listed_in_the_index():
    models = {"1": "vertex/gemini-3.5-flash", "2": "vertex/gemini-3.5-flash"}
    export = debate_to_dict(_state("a1", config=Configuration.A_HOMOGENEOUS)) | {"models": models}
    bundle = build_replay_bundle([export], AGENTS)
    assert bundle[INDEX_FILE]["debates"][0]["models"] == ["vertex/gemini-3.5-flash"]
    assert bundle["a1.json"]["models"] == models


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def test_dashboard_has_every_published_text_in_both_languages():
    """The page maps the unaccented persona names and questions to French and English."""
    script = (FRONTEND / "assets" / "text.js").read_text(encoding="utf-8")
    french, english = script.split("\n  en: {", 1)
    index = json.loads((FRONTEND / "replays" / INDEX_FILE).read_text(encoding="utf-8"))
    for agent in index["agents"].values():
        for copy in (french, english):
            assert json.dumps(agent["archetype"]) + ": [" in copy, agent
    for debate in index["debates"]:
        key = json.dumps(debate["question"]) + ":"
        assert key in english, debate["question"]
        if debate["topic_id"] != "S3":  # no accent to restore
            assert key in french, debate["question"]


def test_english_answers_match_the_recordings_they_translate():
    """Fails when a debate is recorded again and its translation is left behind."""
    index = json.loads((FRONTEND / "replays" / INDEX_FILE).read_text(encoding="utf-8"))
    for debate in index["debates"]:
        recording = json.loads((FRONTEND / "replays" / debate["file"]).read_text(encoding="utf-8"))
        english = json.loads(
            (FRONTEND / "replays" / "en" / debate["file"]).read_text(encoding="utf-8")
        )
        french = [
            {str(r["agent_id"]): r["position"] for r in rs["responses"]}
            for rs in recording["state"]["rounds"]
        ]
        digest = hashlib.sha256(
            json.dumps(french, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        assert english["source_sha256"] == digest, debate["file"]
        assert [set(turn) for turn in english["positions"]] == [set(turn) for turn in french]
        assert all(text.strip() for turn in english["positions"] for text in turn.values())
