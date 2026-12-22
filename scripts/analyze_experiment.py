"""Aggregate experiment runs into a comparative report (spec §9).

Reads run summaries either from PostgreSQL (default) or from a results directory's
``summary.csv``, groups by configuration, and writes a Markdown comparison plus an
aggregate CSV under ``analysis/``.

    uv run python scripts/analyze_experiment.py                 # from the database
    uv run python scripts/analyze_experiment.py --results-dir results/20260629_200737
"""

from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path

from src.analytics import aggregate_runs, aggregates_to_markdown
from src.analytics.export import SUMMARY_FIELDS, rows_to_csv, summary_row
from src.api.schemas import DebateStatus
from src.persistence import (
    DebateRepository,
    create_engine,
    ensure_event_loop_policy,
    make_session_factory,
    ping,
)

DEFAULT_OUT = Path("analysis")
AGG_FIELDS = (
    "configuration", "label", "n_runs", "convergence_rate", "mean_rounds",
    "mean_convergence_index", "std_convergence_index", "mean_polarization",
    "std_polarization", "mean_entropy", "mean_communities",
)


def _rows_from_csv(results_dir: Path) -> list[dict]:
    path = results_dir / "summary.csv"
    if not path.exists():
        raise SystemExit(f"no summary.csv in {results_dir}")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


async def _rows_from_db() -> list[dict]:
    ensure_event_loop_policy()
    engine = create_engine()
    if not await ping(engine):
        await engine.dispose()
        raise SystemExit("PostgreSQL unreachable. Use --results-dir, or start the DB.")
    repo = DebateRepository(make_session_factory(engine))
    rows: list[dict] = []
    for summary in await repo.list_debates(limit=1000):
        if summary.status is not DebateStatus.COMPLETED:
            continue
        stored = await repo.get(summary.debate_id)
        if stored is not None:
            # From the replies, not the stored metrics: their definition changed on 2026-12-22.
            rows.append(summary_row(stored.state))
    await engine.dispose()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment runs (spec §9).")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Read summary.csv from this dir instead of the database.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = (
        _rows_from_csv(args.results_dir)
        if args.results_dir
        else asyncio.run(_rows_from_db())
    )
    if not rows:
        raise SystemExit("no completed runs found to analyse.")

    aggregates = aggregate_runs(rows)
    markdown = aggregates_to_markdown(aggregates)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text(markdown + "\n", encoding="utf-8")
    (args.out / "aggregates.csv").write_text(
        rows_to_csv([a.model_dump() for a in aggregates], AGG_FIELDS), encoding="utf-8"
    )
    # Also re-emit the raw run rows for traceability.
    (args.out / "runs.csv").write_text(rows_to_csv(rows, SUMMARY_FIELDS), encoding="utf-8")

    print(f"Analysed {len(rows)} runs across {len(aggregates)} configurations -> {args.out}\n")
    print(markdown)


if __name__ == "__main__":
    main()
