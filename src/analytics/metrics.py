"""Opinion-dynamics metrics (spec §8.2).

Implemented now (pure-Python/NumPy, no heavy deps):
  - Convergence Index (IC)
  - Shannon Entropy (H)

The remaining metrics (influence matrix W, polarization SP, personality index IP,
eigenvector centrality, realism SR, flip rate TF) land in Phase 4 alongside the
NetworkX graph analytics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def convergence_index(v0: Sequence[float], vt: Sequence[float]) -> float:
    """IC(t) = 1 - Var(V(t)) / Var(V(0)).

    0 => no convergence (same spread as the start), 1 => total consensus.
    Returns 0.0 when the initial vector has no variance (degenerate start).
    """
    var0 = float(np.var(v0))
    if var0 == 0.0:
        return 0.0
    return 1.0 - float(np.var(vt)) / var0


def shannon_entropy(convictions: Sequence[int], *, bins: int = 10) -> float:
    """H = -sum(p_k * log2(p_k)) over the conviction distribution (spec §8.2).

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


def bimodality_coefficient(values: Sequence[float]) -> float:
    """Sarle's bimodality coefficient — polarization proxy (spec §8.2 SP).

    BC = (skewness^2 + 1) / kurtosis   (Pearson's non-excess kurtosis)

    Reference points: uniform -> 5/9 (~0.555), perfect two-camp split -> 1.0,
    consensus (no spread) -> 0.0. BC > 0.555 signals a bimodal (two-camp)
    distribution. (Sarle's BC is the standard computable proxy; Ashman's D needs
    explicitly fitted components.)
    """
    n = len(values)
    if n < 4:
        return 0.0
    arr = np.asarray(values, dtype=float)
    std = arr.std(ddof=0)
    if std == 0.0:
        return 0.0
    z = (arr - arr.mean()) / std
    skew = float(np.mean(z**3))
    kurtosis = float(np.mean(z**4))  # Pearson's; uniform ~1.8, two-point split 1.0
    if kurtosis == 0:
        return 0.0
    return (skew**2 + 1.0) / kurtosis
