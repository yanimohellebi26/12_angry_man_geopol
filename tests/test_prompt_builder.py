"""Tests for the user prompt: the meaning of each vote must reach every agent."""

from src.agents.prompt_builder import build_user_prompt
from src.config_loader import build_debate_config
from src.models.debate import DebateConfig, DebateState, SystemConfig

AGENT = SystemConfig(agent_id=6, archetype="Stratege", provider="p", model="m", system_prompt="s")


def _prompt(config: DebateConfig, round_num: int = 0) -> str:
    state = DebateState(debate_id="d", config=config)
    return build_user_prompt(AGENT, config.question, state, round_num)


def test_prompt_defines_both_votes_at_every_round():
    config = build_debate_config("S2")
    for round_num in (0, 1):
        prompt = _prompt(config, round_num)
        assert f'- "probable" = {config.vote_probable}.' in prompt
        assert f'- "improbable" = {config.vote_improbable}.' in prompt
        assert prompt.index("QUESTION DU DEBAT") < prompt.index("SENS DU VOTE")


def test_prompt_without_definitions_has_no_vote_block():
    # Debates recorded before the definitions existed keep the prompt they were played with.
    assert "SENS DU VOTE" not in _prompt(DebateConfig(topic_id="S1", question="WW3?"))
