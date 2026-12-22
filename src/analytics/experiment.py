"""Aggregate experiment runs into per-configuration comparisons (spec §9).

Pure functions over a list of run-summary dicts (the rows produced by
``analytics.export.summary_row`` — also the columns of ``summary.csv``). Groups by
configuration and reports convergence rate and mean opinion-dynamics metrics, the
A/B/C/D comparison the report is built on.
"""

from __future__ import annotations

from collections.abc import Iterable
from statistics import mean, pstdev

from pydantic import BaseModel, ConfigDict

CONFIG_LABELS = {
    "A": "Homogeneous (same model)",
    "B": "Heterogeneous",
    "C": "Heterogeneous + RAG",
    "D": "Heterogeneous + RAG + fine-tuned",
}


class ConfigAggregate(BaseModel):
    model_config = ConfigDict(frozen=True)

    configuration: str
    label: str
    n_runs: int
    convergence_rate: float
    mean_rounds: float
    mean_convergence_index: float | None  # None: undefined in every run of the group
    std_convergence_index: float | None
    mean_polarization: float
    std_polarization: float
    mean_entropy: float
    mean_communities: float


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def _f(row: dict, key: str) -> float:
    return float(row[key])


def aggregate_runs(rows: Iterable[dict]) -> list[ConfigAggregate]:
    """Group run-summary rows by configuration and compute summary statistics."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row["configuration"]), []).append(row)

    aggregates: list[ConfigAggregate] = []
    for cfg in sorted(groups):
        g = groups[cfg]
        ic = [
            _f(r, "final_convergence_index")
            for r in g
            if r["final_convergence_index"] not in (None, "")
        ]
        pol = [_f(r, "final_polarization") for r in g]
        aggregates.append(
            ConfigAggregate(
                configuration=cfg,
                label=CONFIG_LABELS.get(cfg, cfg),
                n_runs=len(g),
                convergence_rate=mean(_as_bool(r["converged"]) for r in g),
                mean_rounds=mean(_f(r, "n_rounds") for r in g),
                mean_convergence_index=mean(ic) if ic else None,
                std_convergence_index=pstdev(ic) if ic else None,
                mean_polarization=mean(pol),
                std_polarization=pstdev(pol),
                mean_entropy=mean(_f(r, "final_entropy") for r in g),
                mean_communities=mean(_f(r, "n_communities") for r in g),
            )
        )
    return aggregates


def aggregates_to_markdown(
    aggregates: list[ConfigAggregate], *, title: str = "Comparative analysis (spec §9)"
) -> str:
    """Render aggregates as a Markdown comparison table for the report."""
    header = (
        "| Config | Description | Runs | Converged | Avg rounds | "
        "Avg IC | Avg polarization | Avg entropy | Avg communities |"
    )
    sep = "|" + "---|" * 9
    lines = [f"# {title}", "", header, sep]
    for a in aggregates:
        ic = (
            "n/a"
            if a.mean_convergence_index is None
            else f"{a.mean_convergence_index:+.2f}±{a.std_convergence_index:.2f}"
        )
        lines.append(
            f"| {a.configuration} | {a.label} | {a.n_runs} | "
            f"{a.convergence_rate:.0%} | {a.mean_rounds:.1f} | "
            f"{ic} | "
            f"{a.mean_polarization:.2f}±{a.std_polarization:.2f} | "
            f"{a.mean_entropy:.2f} | {a.mean_communities:.1f} |"
        )
    return "\n".join(lines)
