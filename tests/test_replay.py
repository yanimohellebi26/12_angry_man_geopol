"""Tests for the static replay bundle consumed by the dashboard's replay mode."""

import json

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


def test_missing_metrics_are_recomputed():
    export = debate_to_dict(_state("b1"))
    del export["metrics"]
    bundle = build_replay_bundle([export], AGENTS)
    metrics = bundle["b1.json"]["metrics"]
    assert metrics["n_rounds"] == 2
    assert len(metrics["rounds"]) == 2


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
