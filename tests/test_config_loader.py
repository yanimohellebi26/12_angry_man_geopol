"""Tests for YAML config loading and validation."""

import pytest
from pydantic import ValidationError
from src.config_loader import build_debate_config, load_agents, load_topic_specs, load_topics
from src.models.agent_response import NUM_AGENTS


def test_loads_all_twelve_agents():
    agents = load_agents()
    assert len(agents) == NUM_AGENTS
    assert sorted(a.agent_id for a in agents) == list(range(1, NUM_AGENTS + 1))


def test_local_agents_have_fallback():
    # Every local agent needs an API fallback for the API-only start.
    for agent in load_agents():
        if agent.is_local:
            assert agent.fallback_model, f"agent {agent.agent_id} missing fallback"


def test_topics_loaded():
    topics = load_topics()
    assert set(topics) == {"S1", "S2", "S3"}


def test_build_debate_config_resolves_question():
    cfg = build_debate_config("S1", use_rag=True)
    assert cfg.topic_id == "S1"
    assert cfg.question.startswith("Une troisieme guerre")
    assert cfg.use_rag is True


def test_every_topic_is_a_closed_question_with_both_votes_defined():
    for topic in load_topic_specs().values():
        assert topic.probable.startswith("oui"), topic.id
        assert topic.improbable.startswith("non"), topic.id
        # "A ou B ?" has no yes/no answer: that was the flaw of the first S2.
        assert " ou " not in topic.question, topic.id


def test_topic_without_vote_definitions_is_rejected(tmp_path):
    path = tmp_path / "topics.yaml"
    path.write_text('topics:\n  - {id: S9, title: t, question: "q ?"}\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_topic_specs(path)


def test_vote_definitions_reach_the_debate_config():
    cfg = build_debate_config("S2")
    assert cfg.vote_probable == load_topic_specs()["S2"].probable
    assert cfg.vote_improbable == load_topic_specs()["S2"].improbable
