"""Batch experiment runner — the §9.1 protocol (configs x topics x repetitions).

Runs many real debates back-to-back, writing one JSON per run plus an aggregate
``summary.csv`` (one row per run) ready for statistical analysis. This is
network-bound and spends real LLM credit, so it defaults to the FREE Groq agents
(5, 7, 9). Widen ``--agents`` only when you mean to spend.

    # 3 free agents, all topics, config B, 1 run each -> results/<stamp>/
    uv run python scripts/run_experiment.py

    # The real protocol: configs A & B, topics S1 S2, 10 reps each
    uv run python scripts/run_experiment.py --configs A B --topics S1 S2 --repeats 10 --agents 1 5 7 9

Runs are sequential by default (``--concurrency 1``) to stay under provider rate
limits; bump it only for providers you trust to take parallel load.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from src.analytics import compute_metrics
from src.analytics.export import (
    SUMMARY_FIELDS,
    debate_to_dict,
    rows_to_csv,
    summary_row,
)
from src.config_loader import build_debate_config, load_agents, load_topics
from src.models.debate import Configuration, DebateStatus, SystemConfig
from src.orchestrator import DebateOrchestrator
from src.persistence import (
    DebateRepository,
    create_engine,
    ensure_event_loop_policy,
    init_models,
    make_session_factory,
    ping,
)
from src.router import LiteLLMRouter

DEFAULT_FREE_AGENTS = [5, 7, 9]
DEFAULT_OUT = Path("results")
# Config A = same model, different prompts (spec §9.1). GPT-5 mini per the spec.
HOMOGENEOUS_MODEL = "openai/gpt-5-mini"
HOMOGENEOUS_PROVIDER = "openai"
HOMOGENEOUS_FALLBACK = "groq/llama-3.3-70b-versatile"


def _homogenize(
    agents: list[SystemConfig], *, model: str, provider: str, fallback: str | None
) -> list[SystemConfig]:
    """Config A: keep each agent's persona/prompt but route all to one model."""
    return [
        a.model_copy(
            update={
                "provider": provider,
                "model": model,
                "fallback_model": fallback,
                "is_local": False,
                "json_mode": True,
                "max_tokens": 2000,  # reasoning headroom for gpt-5-mini
            }
        )
        for a in agents
    ]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch debate experiment runner (spec §9.1).")
    p.add_argument("--agents", type=int, nargs="+", default=DEFAULT_FREE_AGENTS,
                   help="Agent ids to seat (default: free Groq 5 7 9).")
    p.add_argument("--configs", nargs="+", default=["B"],
                   choices=[c.value for c in Configuration],
                   help="Configurations to sweep (default: B).")
    p.add_argument("--topics", nargs="+", default=None,
                   help="Topic ids (default: every topic in config/topics.yaml).")
    p.add_argument("--repeats", type=int, default=1, help="Repetitions per cell (default: 1).")
    p.add_argument("--rounds", type=int, default=3, help="Max rounds per debate (default: 3).")
    p.add_argument("--threshold", type=int, default=None,
                   help="Agreeing agents to converge (default: all seated agents).")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Debates to run in parallel (default: 1 — gentle on rate limits).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output root dir.")
    p.add_argument("--no-persist", action="store_true",
                   help="Skip writing runs to PostgreSQL (files only).")
    p.add_argument("--homogeneous-model", default=HOMOGENEOUS_MODEL,
                   help=f"Model for Config A (all agents). Default: {HOMOGENEOUS_MODEL}.")
    p.add_argument("--homogeneous-fallback", default=HOMOGENEOUS_FALLBACK,
                   help=f"Fallback for Config A, or 'none'. Default: {HOMOGENEOUS_FALLBACK}.")
    return p.parse_args()


async def _run_one(
    router: LiteLLMRouter,
    agents: list,
    *,
    topic_id: str,
    configuration: Configuration,
    rep: int,
    max_rounds: int,
    threshold: int,
    out_dir: Path,
    rag,
    repository: DebateRepository | None,
) -> dict:
    config = build_debate_config(
        topic_id,
        configuration=configuration,
        max_rounds=max_rounds,
        convergence_threshold=threshold,
        use_rag=configuration in (Configuration.C_HETERO_RAG, Configuration.D_HETERO_RAG_FT),
    )
    debate_id = f"{configuration.value}_{topic_id}_r{rep}"
    started = time.perf_counter()
    state = await DebateOrchestrator(
        router, agents, config, debate_id=debate_id, rag=rag if config.use_rag else None
    ).run()
    elapsed = time.perf_counter() - started

    metrics = compute_metrics(state)
    # The model planned for each seat; each reply also records the one that served it.
    export = debate_to_dict(state, metrics) | {
        "models": {str(a.agent_id): a.model for a in agents}
    }
    (out_dir / f"{debate_id}.json").write_text(
        json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if repository is not None:
        await repository.save(state, status=DebateStatus.COMPLETED, metrics=metrics)
    row = summary_row(state, metrics)
    ic = row["final_convergence_index"]
    print(
        f"  [{debate_id}] rounds={row['n_rounds']} converged={row['converged']} "
        f"IC={'n/a' if ic is None else format(ic, '+.2f')} polar={row['final_polarization']:.2f} "
        f"missing={row['failure_rate']:.0%} fallback={row['fallback_rate']:.0%} ({elapsed:.1f}s)"
    )
    return row


async def main() -> None:
    args = _parse_args()
    all_agents = {a.agent_id: a for a in load_agents()}
    missing = [i for i in args.agents if i not in all_agents]
    if missing:
        raise SystemExit(f"unknown agent ids: {missing}")
    agents = [all_agents[i] for i in args.agents]
    threshold = args.threshold or len(agents)

    # Config A uses a homogeneous model across all seated agents.
    homogeneous_agents = _homogenize(
        agents,
        model=args.homogeneous_model,
        provider=args.homogeneous_model.split("/", 1)[0],
        fallback=None if args.homogeneous_fallback.lower() == "none" else args.homogeneous_fallback,
    )

    def _agents_for(cfg: Configuration) -> list[SystemConfig]:
        return homogeneous_agents if cfg is Configuration.A_HOMOGENEOUS else agents

    topics = load_topics()
    topic_ids = args.topics or list(topics)
    unknown = [t for t in topic_ids if t not in topics]
    if unknown:
        raise SystemExit(f"unknown topic ids: {unknown} (have {list(topics)})")
    configs = [Configuration(c) for c in args.configs]

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = [
        (cfg, topic_id, rep)
        for cfg in configs
        for topic_id in topic_ids
        for rep in range(args.repeats)
    ]
    print(
        f"Experiment {stamp}: {len(cells)} runs "
        f"({len(configs)} configs x {len(topic_ids)} topics x {args.repeats} reps), "
        f"agents={args.agents}, max_rounds={args.rounds}, concurrency={args.concurrency}"
    )
    print(f"Output -> {out_dir}\n")

    # Shared RAG pipeline, built+indexed once, only if a config needs it.
    rag = None
    if any(c in (Configuration.C_HETERO_RAG, Configuration.D_HETERO_RAG_FT) for c in configs):
        from src.rag import RagPipeline

        rag = RagPipeline.build()
        rag.index_corpus()

    # Optional persistence to PostgreSQL (graceful if the DB is down).
    engine = None
    repository: DebateRepository | None = None
    if not args.no_persist:
        engine = create_engine()
        if await ping(engine):
            await init_models(engine)
            repository = DebateRepository(make_session_factory(engine))
            print("Persisting runs to PostgreSQL.\n")
        else:
            await engine.dispose()
            engine = None
            print("PostgreSQL unreachable — writing files only.\n")

    router = LiteLLMRouter()
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def _guarded(cfg: Configuration, topic_id: str, rep: int) -> dict:
        async with semaphore:
            return await _run_one(
                router, _agents_for(cfg),
                topic_id=topic_id, configuration=cfg, rep=rep,
                max_rounds=args.rounds, threshold=threshold, out_dir=out_dir,
                rag=rag, repository=repository,
            )

    try:
        rows = await asyncio.gather(*(_guarded(c, t, r) for c, t, r in cells))
    finally:
        if engine is not None:
            await engine.dispose()

    summary_path = out_dir / "summary.csv"
    summary_path.write_text(rows_to_csv(list(rows), SUMMARY_FIELDS), encoding="utf-8")
    converged = sum(1 for r in rows if r["converged"])
    persisted = " + PostgreSQL" if repository is not None else ""
    print(f"\nDone. {len(rows)} runs, {converged} converged. Summary -> {summary_path}{persisted}")
    stats = router.stats
    print(
        f"Spend: {stats['calls']} LLM calls, {stats['tokens']} tokens, "
        f"~${stats['cost_usd']:.4f}"
    )


if __name__ == "__main__":
    ensure_event_loop_policy()
    asyncio.run(main())
