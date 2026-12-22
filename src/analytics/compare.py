"""Compare experimental conditions with confidence intervals (open-weight A/B/C protocol).

A *condition* is "A:<model>" (every seat on one model), "B" (mixed models) or "C" (the
same mix plus retrieved notes). Repeating A on every model separates the effect of the
model from the effect of mixing: B is compared with the average of the A conditions,
not with a single one. C is compared with B repetition by repetition, because both use
the same seating (which model sits where) for a given repetition.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from statistics import mean, stdev, variance

from pydantic import BaseModel, ConfigDict
from scipy import stats

METRICS = ("final_polarization", "majority_share", "final_convergence_index")


class Interval(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    mean: float
    low: float | None  # None: fewer than 2 observations, or no spread to estimate from
    high: float | None


def _around(center: float, se: float, df: float, n: int) -> Interval:
    if se == 0:  # identical values: a zero-width interval would claim certainty
        return Interval(n=n, mean=center, low=None, high=None)
    half = float(stats.t.ppf(0.975, df)) * se
    return Interval(n=n, mean=center, low=center - half, high=center + half)


def mean_interval(values: Sequence[float]) -> Interval:
    """Mean with its 95% Student interval."""
    if len(values) < 2:
        return Interval(n=len(values), mean=mean(values), low=None, high=None)
    n = len(values)
    return _around(mean(values), stdev(values) / math.sqrt(n), n - 1, n)


def rate_interval(successes: int, n: int) -> Interval:
    """Proportion with its 95% Wilson interval (sane at 0% and 100%)."""
    ci = stats.binomtest(successes, n).proportion_ci(method="wilson")
    return Interval(n=n, mean=successes / n, low=float(ci.low), high=float(ci.high))


def mixed_minus_single(
    mixed: Sequence[float], single: Sequence[Sequence[float]]
) -> Interval | None:
    """mean(B) minus the average of the A means, one per model (Welch-Satterthwaite)."""
    groups = [mixed, *single]
    if not single or any(len(g) < 2 for g in groups):
        return None
    weights = [1.0] + [1.0 / len(single)] * len(single)
    parts = [w**2 * variance(g) / len(g) for w, g in zip(weights, groups, strict=True)]
    center = mean(mixed) - mean(mean(g) for g in single)
    total = sum(parts)
    spread = sum(p**2 / (len(g) - 1) for p, g in zip(parts, groups, strict=True))
    df = total**2 / spread if spread else 1.0
    return _around(center, math.sqrt(total), df, len(mixed))


def paired_difference(after: dict[int, float], before: dict[int, float]) -> Interval | None:
    """mean(after - before) over the repetitions present in both."""
    shared = sorted(after.keys() & before.keys())
    if len(shared) < 2:
        return None
    return mean_interval([after[r] - before[r] for r in shared])


def _values(rows: Iterable[dict], metric: str) -> dict[int, float]:
    return {int(r["repetition"]): float(r[metric]) for r in rows if r[metric] not in (None, "")}


def _show(i: Interval | None, fmt: str = "{:.2f}") -> str:
    if i is None:
        return "n/a"
    if i.low is None or i.high is None:
        return fmt.format(i.mean)
    return f"{fmt.format(i.mean)} [{fmt.format(i.low)}, {fmt.format(i.high)}]"


def comparison_markdown(rows: Sequence[dict]) -> str:
    """Tables per topic: every condition, then the two planned contrasts."""
    lines: list[str] = []
    for topic in sorted({r["topic_id"] for r in rows}):
        cells: dict[str, list[dict]] = {}
        for r in rows:
            if r["topic_id"] == topic:
                cells.setdefault(r["condition"], []).append(r)
        lines += [
            f"## {topic}",
            "",
            "| Condition | n | Unanimous at the end | Polarization | Majority share "
            "| Convergence index | Missing replies |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in sorted(cells):
            g = cells[name]
            unanimous = rate_interval(sum(str(r["converged"]) == "True" for r in g), len(g))
            shown = []
            for metric in METRICS:
                values = list(_values(g, metric).values())
                shown.append(_show(mean_interval(values)) if values else "n/a")
            missing = mean(float(r["failure_rate"]) for r in g)
            lines.append(
                f"| {name} | {len(g)} | {_show(unanimous, '{:.0%}')} | "
                + " | ".join(shown) + f" | {missing:.1%} |"
            )
        single = [cells[c] for c in sorted(cells) if c.startswith("A:")]
        b, c = cells.get("B", []), cells.get("C", [])
        lines += ["", "| Difference | " + " | ".join(METRICS) + " |", "|---|---|---|---|"]
        mix = [
            _show(
                mixed_minus_single(
                    list(_values(b, m).values()), [list(_values(g, m).values()) for g in single]
                ),
                "{:+.2f}",
            )
            for m in METRICS
        ]
        rag = [_show(paired_difference(_values(c, m), _values(b, m)), "{:+.2f}") for m in METRICS]
        lines += [
            "| Mixed models (B) minus average of the single models (A) | " + " | ".join(mix) + " |",
            "| Retrieved notes (C) minus mixed models (B), paired | " + " | ".join(rag) + " |",
            "",
        ]
    return "\n".join(lines)
