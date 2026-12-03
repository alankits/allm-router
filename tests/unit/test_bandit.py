"""Unit and acceptance tests for the Contextual Bandit policy (Phase 4, PLAN section 11)."""

import pytest

from router.config import (
    BanditConfig,
    LogConfig,
    RankerConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.core.normalize import from_openai
from router.core.types import Context
from router.policy.bandit import BanditPolicy, is_low_risk_step


@pytest.fixture
def test_config() -> RouterConfig:
    tiers = {
        "local-small": TierConfig("local-small", "mock", "m1", "http://local/v1"),
        "local-medium": TierConfig("local-medium", "mock", "m2", "http://local/v1"),
        "local-large": TierConfig("local-large", "mock", "m3", "http://local/v1"),
    }
    return RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers=tiers,
        routing=RoutingConfig(default_tier="local-small"),
        aliases={"auto": None},
        ranker=RankerConfig(enabled=False),
        bandit=BanditConfig(
            enabled=True,
            shadow=True,
            algorithm="linucb",
            alpha=0.5,
            exploration_rate=0.05,
        ),
    )


def test_zero_exploration_strictly_equals_ranker(test_config: RouterConfig) -> None:
    """PLAN acceptance test: with exploration set to zero, bandit's choices equal ranker's."""
    test_config.bandit.alpha = 0.0
    test_config.bandit.exploration_rate = 0.0
    policy = BanditPolicy(test_config)

    feats = {"context_tokens": 100}
    # For any baseline tier, the chosen arm must equal that tier exactly
    chosen, _ = policy.select_arm(feats, ranker_tier="local-medium")
    assert chosen == "local-medium"

    chosen_large, _ = policy.select_arm(feats, ranker_tier="local-large")
    assert chosen_large == "local-large"


def test_safety_rules_error_blocks_downward_exploration(test_config: RouterConfig) -> None:
    """PLAN safety rule: no downward exploration on high-risk steps (tool errors, stalls, test failures)."""
    test_config.bandit.exploration_rate = 1.0  # Force exploration attempt
    policy = BanditPolicy(test_config)

    # 1. Step with tool error
    feats_error = {"tool_errors_last_3": 1}
    assert not is_low_risk_step(feats_error)
    _, details = policy.select_arm(feats_error, ranker_tier="local-large")
    # Downward tiers must not be in allowed arms
    assert "local-medium" not in details["allowed_arms"]
    assert "local-small" not in details["allowed_arms"]
    assert details["allowed_arms"] == ["local-large"]

    # 2. Step with stall
    feats_stall = {"repeated_tool_call": True}
    assert not is_low_risk_step(feats_stall)
    _, details_stall = policy.select_arm(feats_stall, ranker_tier="local-medium")
    assert "local-small" not in details_stall["allowed_arms"]

    # 3. Step with test failure
    feats_test_fail = {"test_failure_markers": True}
    assert not is_low_risk_step(feats_test_fail)
    _, details_tf = policy.select_arm(feats_test_fail, ranker_tier="local-large")
    assert "local-medium" not in details_tf["allowed_arms"]


def test_safety_rules_max_one_tier_down(test_config: RouterConfig) -> None:
    """PLAN safety rule: explore only ONE tier down from ranker choice, never two."""
    test_config.bandit.exploration_rate = 1.0  # Force exploration
    policy = BanditPolicy(test_config)

    # Base tier is local-large (index 2); 1 tier down is local-medium (index 1)
    # local-small (index 0) is TWO tiers down and MUST NOT be allowed
    feats_clean = {"tool_errors_last_3": 0, "repeated_tool_call": False}
    assert is_low_risk_step(feats_clean)

    _, details = policy.select_arm(feats_clean, ranker_tier="local-large")
    assert "local-medium" in details["allowed_arms"]
    assert "local-small" not in details["allowed_arms"]


def test_escalation_always_allowed(test_config: RouterConfig) -> None:
    """PLAN safety rule: escalation is always allowed."""
    policy = BanditPolicy(test_config)
    feats = {"tool_errors_last_3": 1}  # High risk

    # Base tier is local-small (index 0); escalation arms local-medium & local-large are allowed
    _, details = policy.select_arm(feats, ranker_tier="local-small")
    assert "local-medium" in details["allowed_arms"]
    assert "local-large" in details["allowed_arms"]


def test_shadow_mode_behaviour(test_config: RouterConfig) -> None:
    """PLAN acceptance test: shadow mode writes choice to features and returns None."""
    test_config.bandit.shadow = True
    policy = BanditPolicy(test_config)

    req = from_openai({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    feats = {"context_tokens": 10}
    ctx = Context(config=test_config)

    # In shadow mode, decide returns None (serving unhindered)
    decision = policy.decide(req, feats, ctx)
    assert decision is None
    # But shadow choice is recorded in feats for logging
    assert "shadow_bandit" in feats
    assert feats["shadow_bandit"]["tier"] in test_config.tiers

    # When shadow mode is turned off, active Decision is returned
    test_config.bandit.shadow = False
    policy_active = BanditPolicy(test_config)
    active_decision = policy_active.decide(req, feats, ctx)
    assert active_decision is not None
    assert active_decision.source == "bandit"
    assert active_decision.tier in test_config.tiers


def test_online_update_and_persistence(tmp_path, test_config: RouterConfig) -> None:
    """Bandit learns from updates and persists parameters across restarts."""
    policy = BanditPolicy(test_config)
    feats = {"context_tokens": 500, "code_ratio": 0.8}

    # Record strong positive reward for local-medium
    policy.update("local-medium", feats, reward=1.0)
    assert policy.arms["local-medium"].n_pulls == 1

    # Save to disk
    save_path = tmp_path / "bandit_model.pkl"
    policy.save(save_path)
    assert save_path.exists()

    # Load in new policy instance
    test_config.bandit.model_path = str(save_path)
    policy_loaded = BanditPolicy(test_config)
    assert policy_loaded.arms["local-medium"].n_pulls == 1
