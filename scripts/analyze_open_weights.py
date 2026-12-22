"""Tables and archive of an open-weight A/B/C run (scripts/run_open_weights.py).

    uv run python scripts/analyze_open_weights.py

Recomputes every metric from the recorded replies and writes to ``--out``: ``runs.csv``
(one row per debate), ``comparison.md`` (95% intervals, planned contrasts) and
``debates.tar.gz`` (the raw debates, with the model that served each reply).
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from src.analytics.compare import comparison_markdown
from src.analytics.export import SUMMARY_FIELDS, rows_to_csv, summary_row
from src.models.debate import DebateState

FIELDS = ("condition", "repetition", *SUMMARY_FIELDS, "majority_share", "served_models")


def debate_row(export: dict) -> dict:
    state = DebateState.model_validate(export["state"])
    tally = state.rounds[-1].vote_tally()
    votes = sum(tally.values())
    served = {r.served_model for rs in state.rounds for r in rs.responses if r.served_model}
    return summary_row(state) | {
        "condition": export["condition"],
        "repetition": export["repetition"],
        "majority_share": round(max(tally.values()) / votes, 6) if votes else None,
        "served_models": " ".join(sorted(served)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyse an open-weight A/B/C run.")
    p.add_argument("--results", type=Path, default=Path("results/open_weights"))
    p.add_argument("--out", type=Path, default=Path("analysis/open_weights"))
    args = p.parse_args()

    manifest = json.loads((args.results / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(f for f in args.results.glob("*.json") if f.name != "manifest.json")
    if not files:
        raise SystemExit(f"no debate in {args.results}")
    rows = [debate_row(json.loads(f.read_text(encoding="utf-8"))) for f in files]

    s = manifest["settings"]
    expected = (len(s["models"]) + 2) * len(s["topics"]) * s["repeats"]
    header = [
        "# Open-weight A/B/C comparison",
        "",
        f"{len(rows)} of {expected} planned debates · {len(s['agents'])} agents · "
        f"{s['rounds']} rounds each · {s['repeats']} repetitions per cell · "
        f"commit `{manifest['commit'][:7]}` · started {manifest['started']}.",
        "",
        "Brackets: 95% intervals. The main outcome is final polarization; the others are "
        "descriptive. When the interval of a difference contains 0, no effect is established.",
        "",
    ]
    text = "\n".join(header) + "\n" + comparison_markdown(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.csv").write_text(rows_to_csv(rows, FIELDS), encoding="utf-8")
    (args.out / "comparison.md").write_text(text, encoding="utf-8")
    with tarfile.open(args.out / "debates.tar.gz", "w:gz") as tar:
        for f in [args.results / "manifest.json", *files]:
            tar.add(f, arcname=f.name)
    print(text)


if __name__ == "__main__":
    main()
