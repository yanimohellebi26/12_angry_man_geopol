"""Tests for experiment aggregation (spec §9 comparative analysis)."""

from src.analytics.experiment import aggregate_runs, aggregates_to_markdown


def _row(cfg, *, converged, rounds, ic, pol, entropy=1.0, comms=1):
    return {
        "debate_id": f"{cfg}_x",
        "topic_id": "S1",
        "configuration": cfg,
        "n_rounds": rounds,
        "converged": converged,
        "final_convergence_index": ic,
        "final_polarization": pol,
        "final_entropy": entropy,
        "most_influential_agent": 1,
        "n_communities": comms,
    }


class TestAggregate:
    def test_groups_by_configuration(self):
        rows = [
            _row("A", converged=True, rounds=1, ic=0.0, pol=0.5),
            _row("A", converged=True, rounds=3, ic=0.4, pol=0.3),
            _row("B", converged=False, rounds=3, ic=0.1, pol=0.8),
        ]
        aggs = {a.configuration: a for a in aggregate_runs(rows)}
        assert set(aggs) == {"A", "B"}
        assert aggs["A"].n_runs == 2
        assert aggs["B"].n_runs == 1

    def test_convergence_rate(self):
        rows = [
            _row("A", converged=True, rounds=1, ic=0.0, pol=0.5),
            _row("A", converged=False, rounds=3, ic=0.1, pol=0.6),
        ]
        assert aggregate_runs(rows)[0].convergence_rate == 0.5

    def test_means_and_std(self):
        rows = [
            _row("A", converged=True, rounds=2, ic=0.0, pol=0.4),
            _row("A", converged=True, rounds=4, ic=0.4, pol=0.6),
        ]
        a = aggregate_runs(rows)[0]
        assert a.mean_rounds == 3.0
        assert abs(a.mean_convergence_index - 0.2) < 1e-9
        assert a.std_polarization > 0  # population std of [0.4, 0.6] = 0.1

    def test_parses_string_booleans_from_csv(self):
        rows = [
            _row("A", converged="True", rounds=1, ic=0.0, pol=0.5),
            _row("A", converged="False", rounds=1, ic=0.0, pol=0.5),
        ]
        assert aggregate_runs(rows)[0].convergence_rate == 0.5

    def test_label_assigned(self):
        aggs = aggregate_runs([_row("C", converged=True, rounds=2, ic=0.0, pol=0.5)])
        assert "RAG" in aggs[0].label


class TestMarkdown:
    def test_table_has_row_per_config(self):
        rows = [
            _row("A", converged=True, rounds=1, ic=0.0, pol=0.5),
            _row("B", converged=False, rounds=3, ic=0.1, pol=0.8),
        ]
        md = aggregates_to_markdown(aggregate_runs(rows))
        assert "| A |" in md
        assert "| B |" in md
        assert md.startswith("# ")
