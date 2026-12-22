"""A/B/C comparison on open-weight models served locally (Ollama, vLLM...).

    uv run python scripts/run_open_weights.py --base-url http://127.0.0.1:11434/v1

Conditions, each played on every topic for ``--repeats`` repetitions:

  A:<model>  the 12 personas on one model, once per model
  B          the models are dealt to the 12 seats, shifted by one seat at each
             repetition so that no persona is tied to a model
  C          same seating as B, plus the retrieved notes in every prompt

Every debate plays the same number of rounds (no early stop), without any fallback
model: a reply that never comes is recorded as missing. One JSON per debate; a debate
already on disk is skipped, so an interrupted run resumes with the same command.
Then: ``scripts/analyze_open_weights.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from src.analytics.export import debate_to_dict, summary_row
from src.config_loader import build_debate_config, load_agents, load_topics
from src.models.debate import Configuration, SystemConfig
from src.orchestrator import DebateOrchestrator
from src.rag import RagPipeline
from src.router import LiteLLMRouter, RouterError
from src.settings import get_settings

DEFAULT_MODELS = [
    "local/llama3.1:8b", "local/qwen2.5:7b", "local/mistral:7b", "local/gemma3:12b",
]
# Longer than any prompt of a 3-round, 12-agent debate: a server with a shorter context
# drops the start of the prompt (question, meaning of the votes) without an error.
CONTEXT_PROBE_WORDS = 8000


def seat(agents: list[SystemConfig], models: list[str], shift: int) -> list[SystemConfig]:
    """Give each seat a model in turn, starting at ``shift``; same settings for all."""
    return [
        a.model_copy(
            update={
                "model": models[(i + shift) % len(models)],
                "provider": models[(i + shift) % len(models)],  # one concurrency cap per model
                "fallback_model": None,
                "json_mode": True,
                "prompt_suffix": "",
                "max_tokens": 2000,  # as in run_experiment.py; 1000 cut replies in our sample
            }
        )
        for i, a in enumerate(agents)
    ]


def plan(models: list[str], topics: list[str], repeats: int) -> list[tuple[str, str, int]]:
    """(condition, topic, repetition), one model at a time first to limit reloads."""
    conditions = [f"A:{m}" for m in models] + ["B", "C"]
    return [(c, t, r) for c in conditions for t in topics for r in range(repeats)]


async def check_context(router: LiteLLMRouter, agent: SystemConfig) -> None:
    prompt = "mot " * CONTEXT_PROBE_WORDS + '\nReponds uniquement: {"ok": true}'
    try:
        result = await router.complete(agent, prompt, temperature=0.0, max_tokens=20)
    except RouterError as exc:
        raise SystemExit(f"{agent.model} does not answer: {exc}") from None
    if result.input_tokens < CONTEXT_PROBE_WORDS:
        raise SystemExit(
            f"{agent.model} read {result.input_tokens} tokens of a {CONTEXT_PROBE_WORDS}-word "
            "prompt: its context is too short (Ollama: OLLAMA_CONTEXT_LENGTH=16384)."
        )
    print(f"  {agent.model}: context OK")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="A/B/C comparison on open-weight models.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--base-url", default=None,
                   help="OpenAI-compatible server of the local/ models "
                        "(default: LOCAL_LLM_BASE_URL).")
    p.add_argument("--topics", nargs="+", default=["S1", "S2"])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--agents", type=int, nargs="+", default=list(range(1, 13)))
    p.add_argument("--timeout", type=float, default=600.0, help="Seconds per LLM call.")
    p.add_argument("--out", type=Path, default=Path("results/open_weights"))
    return p.parse_args()


async def main() -> None:
    args = _parse_args()
    unknown = [t for t in args.topics if t not in load_topics()]
    if unknown:
        raise SystemExit(f"unknown topic ids: {unknown}")
    agents = [a for a in load_agents() if a.agent_id in args.agents]
    env = get_settings()
    if args.base_url:
        env = env.model_copy(update={"local_llm_base_url": args.base_url})
    router = LiteLLMRouter(env, timeout=args.timeout)
    rag = RagPipeline.build()
    rag.index_corpus()

    settings = {
        "models": args.models, "topics": args.topics, "repeats": args.repeats,
        "rounds": args.rounds, "agents": [a.agent_id for a in agents],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["settings"] != settings:
            raise SystemExit(f"{args.out} holds a run with other settings: use another --out")
    else:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        manifest.write_text(
            json.dumps(
                {"settings": settings, "commit": commit,
                 "started": datetime.now(UTC).isoformat(timespec="seconds")},
                indent=2,
            ),
            encoding="utf-8",
        )

    print("Checking each model's context window:")
    for model in args.models:
        await check_context(router, seat(agents[:1], [model], 0)[0])

    cells = plan(args.models, args.topics, args.repeats)
    for done, (condition, topic, rep) in enumerate(cells, start=1):
        debate_id = f"{condition}_{topic}_r{rep}".replace("/", "-").replace(":", "-")
        path = args.out / f"{debate_id}.json"
        if path.exists():
            continue
        single = condition.startswith("A:")
        seats = seat(agents, [condition[2:]] if single else args.models, 0 if single else rep)
        config = build_debate_config(
            topic,
            configuration=Configuration(condition[0]),
            max_rounds=args.rounds,
            convergence_threshold=len(seats),
            stop_on_convergence=False,
            use_rag=condition == "C",
        )
        started = time.perf_counter()
        state = await DebateOrchestrator(
            router, seats, config, debate_id=debate_id, rag=rag if config.use_rag else None
        ).run()
        row = summary_row(state)
        if row["failure_rate"] == 1.0:
            raise SystemExit(f"{debate_id}: no reply at all, is the model server up?")
        export = debate_to_dict(state) | {
            "condition": condition,
            "repetition": rep,
            "models": {str(a.agent_id): a.model for a in seats},
        }
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(export, ensure_ascii=False, indent=1), encoding="utf-8")
        partial.rename(path)
        print(
            f"[{done}/{len(cells)}] {debate_id} unanimous={row['converged']} "
            f"polarization={row['final_polarization']:.2f} missing={row['failure_rate']:.0%} "
            f"({time.perf_counter() - started:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
