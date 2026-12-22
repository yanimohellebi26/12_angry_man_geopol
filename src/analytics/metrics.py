"""Opinion-dynamics metrics (spec §8.2), pure Python / NumPy.

Convergence and polarization are computed on the *signed opinion* of each agent:

    s = +conviction (vote "probable"), -conviction ("improbable"), 0 (abstention)

Conviction alone cannot tell agreement from disagreement: two agents sure of opposite
answers have the same conviction. Up to 2026-12-22 both metrics used conviction only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from src.models.agent_response import AgentResponse, Vote

_SIGN = {Vote.PROBABLE: 1, Vote.IMPROBABLE: -1, Vote.ABSTENTION: 0}


def signed_opinion(response: AgentResponse) -> int:
    """Vote x conviction, from -10 (sure it is improbable) to +10 (sure it is probable)."""
    return _SIGN[response.vote] * response.conviction_score


def convergence_index(v0: Sequence[float], vt: Sequence[float]) -> float:
    """IC(t) = 1 - Var(V(t)) / Var(V(0)), on signed opinions.

    1 = everyone holds the same opinion, 0 = same spread as in round 0, below 0 = the
    opinions have spread out. Always 0 in round 0, so a debate that agrees from the
    start scores 0: read it with the votes. Returns 0.0 when round 0 has no spread.
    """
    var0 = float(np.var(v0))
    if var0 == 0.0:
        return 0.0
    return 1.0 - float(np.var(vt)) / var0


def polarization(opinions: Sequence[float]) -> float:
    """How evenly the group is split into two opposite camps, from 0 to 1.

    P = 2 x min(W+, W-) / (W+ + W-) x (1 - abstentions / n)

    W+ and W- are the total conviction of the "probable" and "improbable" camps.
    0 = a single camp (whatever its convictions), 1 = two camps of equal weight and no
    abstention. At equal conviction, 10 against 2 gives 0.33 and 8 against 4 gives 0.67.
    Agents who abstain (opinion 0) belong to no camp: they lower P in proportion.

    Sarle's bimodality coefficient, used before, ignores camp sizes: on signed opinions
    it stays near 1 even at 10 against 2.
    """
    positive = sum(s for s in opinions if s > 0)
    negative = -sum(s for s in opinions if s < 0)
    if positive == 0 or negative == 0:
        return 0.0
    voting = sum(s != 0 for s in opinions) / len(opinions)
    return 2.0 * min(positive, negative) / (positive + negative) * voting


def shannon_entropy(convictions: Sequence[int], *, bins: int = 10) -> float:
    """H = -sum(p_k * log2(p_k)) over the conviction levels (spec §8.2).

    Describes how much agents differ in *certainty*, not in opinion: the vote is ignored.
    Convictions are in [1, 10]; binned into `bins` buckets. Max = log2(bins).
    """
    if not convictions:
        return 0.0
    hist, _ = np.histogram(convictions, bins=bins, range=(1, 10))
    total = hist.sum()
    if total == 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def max_entropy(bins: int = 10) -> float:
    """Theoretical maximum entropy for the given bin count."""
    return math.log2(bins)
