"""Offline routing metrics (PLAN section 10, step 7).

Labels are the *cheapest tier that was sufficient*, so for a chosen tier t:
- t == label        correct
- t <  label        under-routing  (an insufficient model would fail the step)
- t >  label        over-routing   (paid for capability the step did not need)

Savings are reported against always-frontier (step 4's baseline) in relative
cost units. Under-routing is always printed next to savings (PLAN section 10
failure point: "a router can look cheap by quietly picking weak models").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_TIER_COSTS: dict[int, float] = {0: 1.0, 1: 3.0, 2: 12.0, 3: 45.0}


@dataclass
class RouteMetrics:
    policy: str
    n_steps: int
    accuracy: float
    under_rate: float
    over_rate: float
    avg_cost: float
    savings_vs_frontier: float
    extra: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "n_steps": self.n_steps,
            "accuracy": round(self.accuracy, 4),
            "under_rate": round(self.under_rate, 4),
            "over_rate": round(self.over_rate, 4),
            "avg_cost": round(self.avg_cost, 4),
            "savings_vs_frontier": round(self.savings_vs_frontier, 4),
            **self.extra,
        }


def route_metrics(
    labels: list[int],
    chosen: list[int],
    policy: str,
    costs: dict[int, float] | None = None,
    **extra: Any,
) -> RouteMetrics:
    if len(labels) != len(chosen) or not labels:
        raise ValueError("labels and chosen must be non-empty and the same length")
    tier_costs = costs or DEFAULT_TIER_COSTS
    frontier_cost = len(labels) * max(tier_costs.values())  # always-frontier cost
    n = len(labels)
    under = sum(1 for chosen_tier, label in zip(chosen, labels, strict=True) if chosen_tier < label)
    over = sum(1 for chosen_tier, label in zip(chosen, labels, strict=True) if chosen_tier > label)
    exact = n - under - over
    cost = sum(tier_costs.get(c, max(tier_costs.values())) for c in chosen)
    savings = (frontier_cost - cost) / frontier_cost if frontier_cost > 0 else 0.0
    return RouteMetrics(
        policy=policy,
        n_steps=n,
        accuracy=exact / n,
        under_rate=under / n,
        over_rate=over / n,
        avg_cost=cost / n,
        savings_vs_frontier=savings,
        extra=dict(extra),
    )
