"""Hand-computed metric tests (Phase 3 acceptance)."""

from eval.metrics import route_metrics

COSTS = {0: 1.0, 1: 3.0, 2: 12.0, 3: 45.0}


def test_exact_matches_only() -> None:
    m = route_metrics([0, 1, 2, 3], [0, 1, 2, 3], "oracle", costs=COSTS)
    assert m.accuracy == 1.0
    assert m.under_rate == 0.0 and m.over_rate == 0.0
    # The oracle still saves a lot: it pays only for the tier each step needs,
    # never for the frontier tier everywhere.
    assert m.savings_vs_frontier > 0.6


def test_under_and_over_counts() -> None:
    m = route_metrics([0, 3, 2], [1, 2, 2], "mixed", costs=COSTS)
    assert m.under_rate == 1 / 3  # chose 2 where 3 was needed
    assert m.over_rate == 1 / 3  # chose 1 where 0 was enough
    assert m.accuracy == 1 / 3


def test_savings_against_always_frontier() -> None:
    m = route_metrics([0, 0], [0, 0], "cheapest", costs=COSTS)
    assert m.avg_cost == 1.0
    assert m.savings_vs_frontier == (90.0 - 2.0) / 90.0


def test_mismatched_lengths_raise() -> None:
    import pytest

    with pytest.raises(ValueError):
        route_metrics([0], [], "bad")
