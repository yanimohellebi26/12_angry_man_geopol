"""Tests for the export serialisers (JSON / CSV) used by the API and runner."""

import csv
import io
import json

import pytest
from src.analytics.export import (
    ROUND_FIELDS,
    SUMMARY_FIELDS,
    debate_to_csv,
    debate_to_dict,
    debate_to_json,
    metrics_round_rows,
    response_rows,
    rows_to_csv,
    summary_row,
)
from src.analytics.summary import compute_metrics
from src.models.agent_response import AgentResponse, Vote
from src.models.debate import AgentFailure, DebateConfig, DebateState, RoundState


def _r(agent_id, conviction, vote, targets=(), *, round_num=0):
    return AgentResponse(
        agent_id=agent_id,
        round=round_num,
        position="p",
        conviction_score=conviction,
        target_agents=list(targets),
        vote=vote,
    )


def _two_round_state() -> DebateState:
    cfg = DebateConfig(topic_id="S1", question="q?")
    state = DebateState(debate_id="dbg", config=cfg)
    state = state.with_round(
        RoundState(
            round_num=0,
            responses=(
                _r(1, 8, Vote.PROBABLE, targets=[3]),
                _r(2, 3, Vote.IMPROBABLE, targets=[3]),
                _r(3, 5, Vote.ABSTENTION),
            ),
        )
    )
    state = state.with_round(
        RoundState(
            round_num=1,
            responses=(
                _r(1, 7, Vote.PROBABLE, round_num=1),
                _r(2, 6, Vote.PROBABLE, targets=[1], round_num=1),
                _r(3, 6, Vote.PROBABLE, round_num=1),
            ),
        ),
        converged=True,
    )
    return state


class TestJson:
    def test_round_trips_and_has_both_sections(self):
        state = _two_round_state()
        payload = json.loads(debate_to_json(state))
        assert set(payload) == {"state", "metrics"}
        assert payload["state"]["debate_id"] == "dbg"
        assert payload["metrics"]["n_rounds"] == 2
        assert payload["metrics"]["converged"] is True

    def test_dict_matches_json(self):
        state = _two_round_state()
        assert debate_to_dict(state) == json.loads(debate_to_json(state))

    def test_reuses_supplied_metrics(self):
        state = _two_round_state()
        metrics = compute_metrics(state)
        assert debate_to_dict(state, metrics)["metrics"]["debate_id"] == "dbg"


class TestRoundCsv:
    def test_header_and_row_count(self):
        state = _two_round_state()
        text = debate_to_csv(state, kind="rounds")
        reader = list(csv.DictReader(io.StringIO(text)))
        assert tuple(reader[0]) == ROUND_FIELDS
        assert len(reader) == 2  # one row per round

    def test_vote_columns_split_out(self):
        rows = metrics_round_rows(compute_metrics(_two_round_state()))
        assert rows[0]["votes_probable"] == 1
        assert rows[0]["votes_improbable"] == 1
        assert rows[0]["votes_abstention"] == 1
        assert rows[1]["votes_probable"] == 3


class TestResponseCsv:
    def test_one_row_per_agent_per_round(self):
        state = _two_round_state()
        text = debate_to_csv(state, kind="responses")
        reader = list(csv.DictReader(io.StringIO(text)))
        assert len(reader) == 6  # 3 agents x 2 rounds
        assert reader[0]["agent_id"] == "1"
        assert reader[0]["vote"] == "probable"

    def test_target_and_citation_counts(self):
        rows = response_rows(_two_round_state())
        first = next(r for r in rows if r["agent_id"] == 1 and r["round_num"] == 0)
        assert first["n_targets"] == 1
        assert first["n_citations"] == 0


class TestMissingReplies:
    """Seat 3 never answers, seat 2 answers through its fallback model."""

    def _state(self) -> DebateState:
        state = DebateState(debate_id="gap", config=DebateConfig(topic_id="S1", question="q?"))
        for n in (0, 1):
            state = state.with_round(
                RoundState(
                    round_num=n,
                    responses=(
                        _r(1, 8, Vote.PROBABLE, round_num=n),
                        _r(2, 4, Vote.IMPROBABLE, round_num=n).model_copy(
                            update={"served_model": "backup/m", "used_fallback": True}
                        ),
                    ),
                    failures=(
                        AgentFailure(agent_id=3, round=n, reason="router_error", attempts=1),
                    ),
                )
            )
        return state

    def test_rates_in_the_summary(self):
        row = summary_row(self._state())
        assert row["failure_rate"] == pytest.approx(2 / 6, abs=1e-6)
        assert row["fallback_rate"] == pytest.approx(2 / 6, abs=1e-6)

    def test_missing_reply_keeps_a_row_without_a_vote(self):
        rows = response_rows(self._state())
        assert len(rows) == 6
        silent = [r for r in rows if r["agent_id"] == 3]
        assert all(r["failure_reason"] == "router_error" and "vote" not in r for r in silent)
        assert next(r for r in rows if r["agent_id"] == 2)["served_model"] == "backup/m"

    def test_metrics_leave_the_missing_agent_out(self):
        metrics = compute_metrics(self._state())
        assert [r.missing_responses for r in metrics.rounds] == [1, 1]
        assert metrics.rounds[0].votes == {"probable": 1, "improbable": 1, "abstention": 0}
        assert 3 not in metrics.flip_rate


class TestSummary:
    def test_summary_row_fields(self):
        row = summary_row(_two_round_state())
        assert set(row) == set(SUMMARY_FIELDS)
        assert row["debate_id"] == "dbg"
        assert row["topic_id"] == "S1"
        assert row["configuration"] == "B"
        assert row["n_rounds"] == 2
        assert row["converged"] is True

    def test_summary_csv_aggregate(self):
        rows = [summary_row(_two_round_state()), summary_row(_two_round_state())]
        text = rows_to_csv(rows, SUMMARY_FIELDS)
        parsed = list(csv.DictReader(io.StringIO(text)))
        assert len(parsed) == 2
        assert tuple(parsed[0]) == SUMMARY_FIELDS


class TestErrors:
    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="unknown export kind"):
            debate_to_csv(_two_round_state(), kind="bogus")
