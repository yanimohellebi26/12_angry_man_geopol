"""Tests for the open-weight A/B/C protocol: seating, plan, intervals, contrasts."""

from collections import Counter

import pytest
from scripts.run_open_weights import plan, seat
from src.analytics.compare import (
    comparison_markdown,
    mean_interval,
    mixed_minus_single,
    paired_difference,
    rate_interval,
)
from src.config_loader import load_agents

MODELS = ["local/a", "local/b", "local/c", "local/d"]


class TestSeating:
    def test_every_model_gets_the_same_number_of_seats(self):
        seats = seat(list(load_agents()), MODELS, 0)
        assert Counter(s.model for s in seats) == dict.fromkeys(MODELS, 3)

    def test_the_shift_moves_each_persona_through_every_model(self):
        agents = list(load_agents())
        seen = [{seat(agents, MODELS, r)[i].model for r in range(4)} for i in range(12)]
        assert all(s == set(MODELS) for s in seen)

    def test_no_setting_of_the_original_model_survives(self):
        for s in seat(list(load_agents()), MODELS[:1], 0):
            assert (s.fallback_model, s.json_mode, s.prompt_suffix) == (None, True, "")

    def test_plan_repeats_a_on_each_model(self):
        cells = plan(MODELS, ["S1", "S2"], 10)
        assert len(cells) == len(set(cells)) == (4 + 2) * 2 * 10


class TestIntervals:
    def test_mean_interval(self):
        i = mean_interval([1.0, 2.0, 3.0])
        assert i.mean == 2.0
        assert i.high - i.mean == pytest.approx(4.302653 / 3**0.5, rel=1e-5)

    def test_single_value_has_no_interval(self):
        assert mean_interval([1.0]).low is None

    def test_a_rate_of_zero_keeps_some_uncertainty(self):
        i = rate_interval(0, 10)
        assert i.mean == 0.0
        assert i.high == pytest.approx(0.2775, abs=1e-3)


class TestContrasts:
    def test_mixing_is_compared_with_the_average_single_model(self):
        # One model polarizes, the other does not: B in between is not an effect.
        i = mixed_minus_single([0.4, 0.5, 0.6], [[0.0, 0.1, 0.2], [0.8, 0.9, 1.0]])
        assert i.mean == pytest.approx(0.0)
        assert i.low < 0 < i.high

    def test_two_groups_match_welch(self):
        from scipy import stats

        a, b = [1.0, 2.0, 4.0, 3.0], [2.0, 5.0, 9.0]
        i = mixed_minus_single(a, [b])
        ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval()
        assert (i.low, i.high) == pytest.approx((ci.low, ci.high))

    def test_paired_uses_shared_repetitions_only(self):
        i = paired_difference({0: 0.5, 1: 0.7, 2: 0.9}, {0: 0.4, 1: 0.5})
        assert i.n == 2
        assert i.mean == pytest.approx(0.15)


def test_markdown_covers_conditions_and_contrasts():
    rows = [
        {"condition": c, "topic_id": "S1", "repetition": r, "converged": r == 0,
         "final_polarization": 0.1 * r, "majority_share": 1 - 0.1 * r,
         "final_convergence_index": None if r == 1 else 0.2, "failure_rate": 0.0}
        for c in ("A:local/a", "A:local/b", "B", "C") for r in range(3)
    ]
    text = comparison_markdown(rows)
    assert "| A:local/b | 3 | 33% [" in text
    assert "| Retrieved notes (C) minus mixed models (B), paired | +0.00 |" in text
