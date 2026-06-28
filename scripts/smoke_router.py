"""Manual smoke test — makes ONE real API call for a chosen agent.

Run it yourself with your real keys in `.env`. Defaults to agent 5 (Groq, FREE)
so you can validate the whole chain without spending anything.

    uv run python scripts/smoke_router.py        # agent 5 (Groq, free)
    uv run python scripts/smoke_router.py 9       # agent 9 (Cerebras, free)
    uv run python scripts/smoke_router.py 4       # agent 4 (Anthropic, PAID)
"""

from __future__ import annotations

import asyncio
import sys

from src.config_loader import load_agents
from src.router import LiteLLMRouter

QUESTION = "En une phrase: une troisieme guerre mondiale est-elle probable d'ici 5 ans ?"


async def main(agent_id: int) -> None:
    agents = {a.agent_id: a for a in load_agents()}
    if agent_id not in agents:
        raise SystemExit(f"Unknown agent_id {agent_id}; choose 1..12")
    agent = agents[agent_id]

    print(f"Agent {agent.agent_id} — {agent.archetype}")
    print(f"  model:    {agent.model}")
    print(f"  fallback: {agent.fallback_model}\n")

    router = LiteLLMRouter()
    result = await router.complete(
        agent, QUESTION, temperature=0.7, max_tokens=120, json_mode=False
    )

    print("--- Reponse ---")
    print(result.content)
    print("\n--- Metrics ---")
    print(f"  model used:  {result.model} (fallback={result.used_fallback})")
    print(f"  tokens:      in={result.input_tokens} out={result.output_tokens}")
    print(f"  cost:        ${result.cost_usd:.6f}")
    print(f"  retries:     {result.retries}")


if __name__ == "__main__":
    aid = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    asyncio.run(main(aid))
