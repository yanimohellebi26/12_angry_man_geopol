"""Tests for YAML config loading and validation."""

from src.config_loader import build_debate_config, load_agents, load_topics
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
