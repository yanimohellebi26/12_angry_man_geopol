"""Tests for opinion-dynamics metrics (spec §8.2)."""

import math

from src.analytics.metrics import convergence_index, max_entropy, shannon_entropy


class TestConvergenceIndex:
    def test_total_consensus_is_one(self):
        # All agents identical at t => zero variance => IC = 1.
        assert convergence_index([1, 5, 10, 3], [7, 7, 7, 7]) == 1.0

    def test_no_change_is_zero(self):
        v = [1, 5, 10, 3]
        assert convergence_index(v, v) == 0.0

    def test_degenerate_start_returns_zero(self):
        # No initial spread => undefined ratio => defined as 0.0.
        assert convergence_index([5, 5, 5], [1, 9, 2]) == 0.0


class TestShannonEntropy:
    def test_empty_is_zero(self):
        assert shannon_entropy([]) == 0.0

    def test_all_same_bin_is_zero(self):
        assert shannon_entropy([5, 5, 5, 5]) == 0.0

    def test_uniform_spread_approaches_max(self):
        convictions = list(range(1, 11))  # one per bin
        assert math.isclose(shannon_entropy(convictions), max_entropy(10), rel_tol=1e-9)
