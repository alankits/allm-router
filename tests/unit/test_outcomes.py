"""Tests for outcome signals, rewards, credit assignment, and store recording (Phase 4)."""

import pytest

from router.core.normalize import from_openai
from router.core.types import Decision
from router.outcomes.reward import (
    assign_credit,
    credit_weights,
    step_reward,
)
from router.outcomes.signals import (
    correction_after_step,
    outcome_signals,
    passing_test_markers,
)
from router.store.sqlite import DecisionStore


def test_passing_markers_and_corrections() -> None:
    assert passing_test_markers("5 passed, 0 failed in 0.12s")
    assert passing_test_markers("All checks passed!")
    assert passing_test_markers("successfully deployed")
    assert not passing_test_markers("command failed with exit code 1")

    assert correction_after_step("revert that change")
    assert correction_after_step("undo what you just did")
    assert correction_after_step("that is wrong, please try again")
    assert not correction_after_step("looks great, now add the next function")


def test_outcome_signals_detection() -> None:
    req = from_openai({
        "model": "auto",
        "messages": [
            {"role": "user", "content": "Please run the tests"},
            {"role": "tool", "content": "FAILED test_something.py - AssertionError"},
            {"role": "user", "content": "That didn't work, revert it"},
        ],
    })
    feats = {
        "tool_errors_last_3": 1,
        "test_failure_markers": True,
        "repeated_tool_call": False,
    }
    signals = outcome_signals(feats, req)
    assert signals["bad"] is True
    assert signals["tool_error"] is True
    assert signals["test_failure"] is True
    assert signals["correction"] is True


def test_step_reward_calculation() -> None:
    # Clean step with default cost
    clean_outcome = {"bad": False, "passing": False}
    reward_clean, parts = step_reward(clean_outcome, chosen_cost=0.0, lam=0.15)
    assert reward_clean == 1.0
    assert parts["success"] is True

    # Clean step with passing bonus
    passing_outcome = {"bad": False, "passing": True}
    reward_passing, parts = step_reward(passing_outcome, chosen_cost=0.0, lam=0.15)
    assert reward_passing == 1.0  # clamped to 1.0

    # Bad step with cost penalty
    bad_outcome = {"bad": True, "passing": False}
    reward_bad, parts = step_reward(bad_outcome, chosen_cost=1.0, lam=0.15)
    assert reward_bad == -0.15
    assert parts["success"] is False

    # Explicit feedback override
    r_override, parts = step_reward(bad_outcome, chosen_cost=1.0, explicit_feedback=1.0)
    assert r_override == 1.0
    r_override_neg, parts = step_reward(clean_outcome, chosen_cost=0.0, explicit_feedback=-1.0)
    assert r_override_neg == -1.0


def test_credit_weights_and_assignment() -> None:
    w = credit_weights(3)
    assert len(w) == 3
    assert pytest.approx(sum(w)) == 1.0
    assert w[0] > w[1] > w[2]

    assigned = assign_credit([0.5, 0.8, -0.4], lookback=2)
    assert len(assigned) == 3
    # Final step updated by weight * final
    assert assigned[-1] != -0.4


def test_store_record_outcome_and_feedback(tmp_path) -> None:
    store = DecisionStore(tmp_path / "test.db")
    dec = Decision(
        model="qwen3:8b",
        tier="local-large",
        source="ranker",
        reason="cheapest sufficient tier",
        features={"context_tokens": 100},
    )
    did = store.start_decision(dec, session_id="sess_123", api_format="openai")
    store.finish_decision(did, 100, 50, 0.001, 15.0)

    # Record outcome signal
    oid = store.record_outcome(did, "stall", 1.0)
    assert oid > 0

    outcomes = store.get_outcomes(did)
    assert len(outcomes) == 1
    assert outcomes[0]["signal"] == "stall"
    assert outcomes[0]["value"] == 1.0

    # Record explicit feedback
    fb_id = store.record_feedback("sess_123", is_good=True)
    assert fb_id is not None
    outcomes2 = store.get_outcomes(did)
    assert len(outcomes2) == 2
    assert outcomes2[1]["signal"] == "explicit_feedback"
    assert outcomes2[1]["value"] == 1.0

    # Feedback on non-existent session
    assert store.record_feedback("non_existent", is_good=False) is None
    store.close()
