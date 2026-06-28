"""Manual smoke test — runs a REAL mini-debate with free agents only.

Defaults to agents 5, 7, 9 (all Groq, FREE) so you can watch the table turn
without spending. Pass agent ids to customise.

    uv run python scripts/smoke_debate.py                # agents 5,7,9 / 2 rounds
    uv run python scripts/smoke_debate.py 5 7 9 6        # + Gemini (free)
"""

from __future__ import annotations

import asyncio
import sys

from src.analytics import compute_metrics
from src.config_loader import build_debate_config, load_agents
from src.models.debate import Configuration
from src.orchestrator import DebateOrchestrator
from src.router import LiteLLMRouter

DEFAULT_FREE_AGENTS = [5, 7, 9]


async def main(agent_ids: list[int]) -> None:
    all_agents = {a.agent_id: a for a in load_agents()}
    agents = [all_agents[i] for i in agent_ids]

    # Small debate: 2 rounds, consensus = all selected agents agree.
    config = build_debate_config(
        "S1",
        configuration=Configuration.B_HETEROGENEOUS,
        max_rounds=2,
        convergence_threshold=len(agents),
        max_tokens=400,
    )

    print(f"Debat S1 — {config.question}")
    print(f"Agents: {[f'{a.agent_id}:{a.archetype}' for a in agents]}\n")

    router = LiteLLMRouter()
    state = await DebateOrchestrator(router, agents, config).run()

    for rs in state.rounds:
        print(f"\n===== TOUR {rs.round_num} =====")
        for r in sorted(rs.responses, key=lambda x: x.agent_id):
            print(f"  [Agent {r.agent_id}] vote={r.vote.value} conv={r.conviction_score}/10")
            print(f"     position: {r.position}")
        tally = rs.vote_tally()
        print(f"  -> votes: { {v.value: c for v, c in tally.items()} }")

    print(f"\nConverged: {state.converged} in {state.current_round} round(s).")

    m = compute_metrics(state)
    print("\n===== METRIQUES (spec §8) =====")
    for rm in m.rounds:
        print(
            f"  Tour {rm.round_num}: IC={rm.convergence_index:+.2f} "
            f"entropie={rm.shannon_entropy:.2f} polarisation={rm.polarization:.2f} "
            f"conviction_moy={rm.mean_conviction:.1f} votes={rm.votes}"
        )
    print(f"  Agent le plus influent (PageRank): {m.most_influential_agent}")
    print(f"  Communautes detectees: {[list(c) for c in m.communities]}")
    print(f"  Flip rates: { {k: round(v, 2) for k, v in m.flip_rate.items()} }")


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]] or DEFAULT_FREE_AGENTS
    asyncio.run(main(ids))
