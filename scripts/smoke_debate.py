"""Manual smoke test — runs a REAL mini-debate (3 agents, 2 rounds by default).

Defaults to agents 5, 7, 9 (all Groq, FREE) so you can watch the table turn
without spending. Pass agent ids to customise, ``--model`` to seat every agent
on one model (Config A), ``--rag`` to ground them in the corpus indexed in the
Qdrant container (``docker compose up -d qdrant``).

    uv run python scripts/smoke_debate.py                # agents 5,7,9 / 2 rounds
    uv run python scripts/smoke_debate.py 5 7 9 6        # + Gemini (free)
    uv run python scripts/smoke_debate.py --model vertex/gemini-3.5-flash --rag
"""

from __future__ import annotations

import argparse
import asyncio

from src.analytics import compute_metrics
from src.config_loader import build_debate_config, load_agents
from src.models.debate import Configuration
from src.orchestrator import DebateOrchestrator
from src.router import LiteLLMRouter
from src.settings import get_settings

DEFAULT_FREE_AGENTS = [5, 7, 9]


async def main(args: argparse.Namespace) -> None:
    all_agents = {a.agent_id: a for a in load_agents()}
    agents = [all_agents[i] for i in args.agents]
    configuration = Configuration.B_HETEROGENEOUS
    if args.model:
        # Same persona prompts, one model for everyone (Config A), no fallback.
        configuration = Configuration.A_HOMOGENEOUS
        agents = [
            a.model_copy(
                update={
                    "provider": args.model.split("/", 1)[0],
                    "model": args.model,
                    "fallback_model": None,
                    "json_mode": True,
                    "max_tokens": 2000,
                }
            )
            for a in agents
        ]

    # Small debate: consensus = all selected agents agree.
    config = build_debate_config(
        args.topic,
        configuration=configuration,
        max_rounds=args.rounds,
        convergence_threshold=len(agents),
        max_tokens=400,
        use_rag=args.rag,
    )

    rag = None
    if args.rag:
        from src.rag import RagPipeline

        rag = RagPipeline.build(qdrant_url=get_settings().qdrant_url)
        print(f"RAG: {rag.index_corpus()} chunks indexed in Qdrant ({get_settings().qdrant_url})")

    print(f"Debat {args.topic} — {config.question}")
    print(f"Agents: {[f'{a.agent_id}:{a.archetype} [{a.model}]' for a in agents]}\n")

    router = LiteLLMRouter()
    state = await DebateOrchestrator(router, agents, config, rag=rag).run()

    for rs in state.rounds:
        print(f"\n===== TOUR {rs.round_num} =====")
        for r in sorted(rs.responses, key=lambda x: x.agent_id):
            print(f"  [Agent {r.agent_id}] vote={r.vote.value} conv={r.conviction_score}/10")
            print(f"     position: {r.position}")
            for c in r.rag_citations:
                print(f"     source: {c.source}")
        tally = rs.vote_tally()
        print(f"  -> votes: { {v.value: c for v, c in tally.items()} }")

    print(f"\nConverged: {state.converged} in {state.current_round} round(s).")

    m = compute_metrics(state)
    print("\n===== METRIQUES (spec §8) =====")
    for rm in m.rounds:
        ic = "n/a" if rm.convergence_index is None else f"{rm.convergence_index:+.2f}"
        print(
            f"  Tour {rm.round_num}: IC={ic} manquants={rm.missing_responses} "
            f"entropie={rm.shannon_entropy:.2f} polarisation={rm.polarization:.2f} "
            f"conviction_moy={rm.mean_conviction:.1f} votes={rm.votes}"
        )
    print(f"  Agent le plus influent (PageRank): {m.most_influential_agent}")
    print(f"  Communautes detectees: {[list(c) for c in m.communities]}")
    flips = {k: None if v is None else round(v, 2) for k, v in m.flip_rate.items()}
    print(f"  Flip rates: {flips}")
    stats = router.stats
    print(f"\nLLM: {stats['calls']} calls, {stats['tokens']} tokens, ~${stats['cost_usd']:.4f}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real mini-debate smoke test.")
    p.add_argument("agents", type=int, nargs="*", default=DEFAULT_FREE_AGENTS,
                   help="Agent ids (default: free Groq 5 7 9).")
    p.add_argument("--model", default=None,
                   help="Seat every agent on this LiteLLM model (Config A), e.g. vertex/gemini-3.5-flash.")
    p.add_argument("--rag", action="store_true",
                   help="Ground the agents in the corpus indexed in the Qdrant container.")
    p.add_argument("--topic", default="S1", help="Topic id (default: S1).")
    p.add_argument("--rounds", type=int, default=2, help="Max rounds (default: 2).")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(_parse_args()))
