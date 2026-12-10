"""Build the dashboard's static replay bundle from recorded debates.

The dashboard (``frontend/index.html``) switches to *replay mode* when no API
answers — e.g. when ``frontend/`` is hosted as a static site — and replays the
debates found in ``frontend/replays/`` round by round, with no LLM call.

    # from the per-run JSON files written by run_experiment.py
    uv run python scripts/export_replays.py results/20260629_200737/*.json

    # or every completed debate stored in PostgreSQL
    uv run python scripts/export_replays.py --from-db

Then check it locally: ``python -m http.server -d frontend 8080`` and open
http://127.0.0.1:8080 (static server = no API = replay mode).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.analytics import debate_to_dict
from src.analytics.replay import build_replay_bundle
from src.api.schemas import DebateStatus
from src.config_loader import load_agents
from src.persistence import (
    DebateRepository,
    create_engine,
    ensure_event_loop_policy,
    make_session_factory,
    ping,
)

DEFAULT_OUT = Path("frontend/replays")


def _exports_from_files(paths: list[Path]) -> list[dict]:
    exports = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "state" in payload:  # skip non-debate files (e.g. stray summaries)
            exports.append(payload)
        else:
            print(f"skip {path} (not a debate export)")
    return exports


async def _exports_from_db() -> list[dict]:
    ensure_event_loop_policy()
    engine = create_engine()
    if not await ping(engine):
        await engine.dispose()
        raise SystemExit("PostgreSQL unreachable. Pass JSON files instead, or start the DB.")
    repo = DebateRepository(make_session_factory(engine))
    exports = []
    for summary in await repo.list_debates(limit=1000):
        if summary.status is not DebateStatus.COMPLETED:
            continue
        stored = await repo.get(summary.debate_id)
        if stored is not None:
            exports.append(debate_to_dict(stored.state, stored.metrics))
    await engine.dispose()
    return exports


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the static replay bundle.")
    parser.add_argument("files", nargs="*", type=Path, help="Debate export JSON files.")
    parser.add_argument("--from-db", action="store_true", help="Read debates from PostgreSQL.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if bool(args.files) == args.from_db:
        parser.error("pass either JSON files or --from-db")

    exports = asyncio.run(_exports_from_db()) if args.from_db else _exports_from_files(args.files)
    if not exports:
        raise SystemExit("no debate to export.")

    bundle = build_replay_bundle(exports, load_agents())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in bundle.items():
        (args.out / name).write_text(
            json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(f"{len(bundle) - 1} debate(s) -> {args.out}/ (+ index.json)")


if __name__ == "__main__":
    main()
