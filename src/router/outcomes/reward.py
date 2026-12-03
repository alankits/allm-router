"""Reward (Phase 4): success − λ × cost, with credit assignment.

Every step's reward lives in [−1, +1]: the step's own outcome (success/penalty
signals) dominates; λ scales the cost term. Tier costs are *relative* — real
price tables live in the tier config; online learning only needs ordering.

Credit assignment (PLAN section 11): a session outcome is shared across its
last few steps with an exponential-decay weight, so the step that most likely
caused the outcome gets the largest share.
"""

from __future__ import annotations

from typing import Any

# Relative per-step costs for benchmark/deployment tiers 0-3. Shared with
# eval/metrics.py (the offline report imports this table).
DEFAULT_TIER_COSTS: dict[int, float] = {0: 1.0, 1: 3.0, 2: 12.0, 3: 45.0}

DEFAULT_LAMBDA = 0.15  # λ: cost weight in the reward


def normalize_cost(tier: int | float, costs: dict[int, float] | None = None) -> float:
    """Tier cost scaled into [0, 1] against the most expensive tier."""
    table = costs or DEFAULT_TIER_COSTS
    worst = max(table.values()) or 1.0
    return float(table.get(int(tier), worst)) / worst


def step_reward(
    outcome: dict[str, Any],
    chosen_cost: float,
    lam: float = DEFAULT_LAMBDA,
    explicit_feedback: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Reward for one executed step.

    - success: no bad signal in the next step (errors, failing tests, stalls,
      correction-style user message).
    - a passing-test or verification marker adds a small bonus when the step
      otherwise looked clean.
    - explicit user feedback (`router feedback good|bad`) is a strong signal:
      it overrides the inferred outcome entirely.
    """
    bad = bool(outcome.get("bad"))
    passing = bool(outcome.get("passing")) and not bad
    success = not bad
    value = (1.0 if success else 0.0) + (0.25 if passing else 0.0) - lam * float(chosen_cost)
    value = max(-1.0, min(1.0, value))
    if explicit_feedback is not None:
        value = 1.0 if explicit_feedback > 0 else -1.0
    parts = {
        "success": success,
        "passing_bonus": passing,
        "explicit_feedback": explicit_feedback,
    }
    return round(value, 4), parts


def credit_weights(lookback: int) -> list[float]:
    """Exponential-decay weights over the last `lookback` steps, newest first.

    Sums to (≤) 1; the newest step (most likely the cause) gets the most.
    """
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    raw = [0.5**i for i in range(lookback)]
    total = sum(raw)
    return [w / total for w in raw]


def assign_credit(session_rewards: list[float], lookback: int = 3) -> list[float]:
    """Spread the final session outcome across the last `lookback` steps.

    Usage: the caller feeds the observed final-step reward here; earlier steps
    of the session get a decaying share of it. Rewards keep their size but
    gain weight from the shared outcome (weighted, not replaced).
    """
    weights = credit_weights(lookback)
    final = session_rewards[-1] if session_rewards else 0.0
    out = list(session_rewards)
    for i, w in enumerate(weights):
        index = len(out) - 1 - i
        if index < 0:
            break
        out[index] = round(out[index] + w * final, 4)
    return out
