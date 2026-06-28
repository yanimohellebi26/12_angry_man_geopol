"""Load and validate YAML config files into typed models (fail-fast at boundaries)."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.models.agent_response import NUM_AGENTS
from src.models.debate import DebateConfig, SystemConfig

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping at top level of {path}")
    return data


def load_agents(path: Path | None = None) -> tuple[SystemConfig, ...]:
    """Load the 12 agent configs, validating completeness and unique ids."""
    data = _read_yaml(path or CONFIG_DIR / "agents.yaml")
    raw = data.get("agents", [])
    agents = tuple(SystemConfig(**entry) for entry in raw)

    ids = sorted(a.agent_id for a in agents)
    expected = list(range(1, NUM_AGENTS + 1))
    if ids != expected:
        raise ValueError(f"agents.yaml must define agents {expected}, got {ids}")
    return agents


def load_topics(path: Path | None = None) -> dict[str, str]:
    """Return {topic_id: question}."""
    data = _read_yaml(path or CONFIG_DIR / "topics.yaml")
    return {t["id"]: t["question"] for t in data.get("topics", [])}


def build_debate_config(topic_id: str, **overrides) -> DebateConfig:
    """Construct a DebateConfig for a topic id, applying any overrides."""
    topics = load_topics()
    if topic_id not in topics:
        raise KeyError(f"Unknown topic_id {topic_id!r}; known: {sorted(topics)}")
    return DebateConfig(topic_id=topic_id, question=topics[topic_id], **overrides)
