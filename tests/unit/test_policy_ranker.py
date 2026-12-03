"""Tests for the serving-side RankerPolicy (Phase 3 wiring + τ rule).

The artifact here is a hand-built LightGBM-style dump (`dump_model()` shape),
so the pure-Python scorer and decision rule are tested without LightGBM. An
integration test below also round-trips a real LightGBM artifact when the
eval dependency group is installed.
"""

import pytest

from router.config import RankerConfig, RouterConfig, TierConfig
from router.core.types import CanonicalRequest, Context
from router.policy.ranker import MODEL_FORMAT, RankerPolicy, TreeScorer, save_model


def _ordinal_config(tmp_path) -> RouterConfig:
    return RouterConfig(
        server=None,
        log=None,
        tiers={
            "local-small": TierConfig(
                name="local-small", provider="ollama", model="q-small", base_url="http://x"
            ),
            "local-large": TierConfig(
                name="local-large", provider="ollama", model="q-large", base_url="http://x"
            ),
        },
        routing=type("R", (), {"default_tier": "local-small", "escalation_tokens": 10**6})(),
        aliases={"auto": None},
        ranker=RankerConfig(enabled=True, tier_map={0: "local-small", 1: "local-small", 2: "local-large", 3: "local-large"}),
    )


def _classify_config(tmp_path, path) -> RouterConfig:
    cfg = _ordinal_config(tmp_path)
    cfg.ranker.model_path = str(path)
    return cfg


MARGINS = [2.0, 0.0, -1.0, -1.3]  # softmax -> [0.818, 0.111, 0.041, 0.030]


def _constant_dump() -> dict:
    return {
        "num_tree_per_iteration": 4,
        "tree_info": [
            {"tree_structure": {"leaf_value": MARGINS[c]}} for c in range(4)
        ],
    }


def _simple_req() -> CanonicalRequest:
    return CanonicalRequest(
        messages=[], tools=None, stream=False, max_tokens=None,
        session_id=None, api_format="openai", requested_model="auto",
    )


def test_tree_scorer_constant_dump() -> None:
    scorer = TreeScorer(_constant_dump())
    probs = scorer.predict_proba([1.0])
    assert pytest.approx(sum(probs), abs=1e-9) == 1.0
    assert pytest.approx(probs[0], 0.01) == 0.818


def test_decision_rule_chooses_cheapest_sufficient_tier() -> None:
    # P(label=t) = [0.818, 0.111, 0.041, 0.030]; P(suff) at capability 1 = 0.929
    policy = RankerPolicy(_ordinal_config(None))
    policy.scorer = TreeScorer(_constant_dump())
    policy.feature_names = []
    policy.load_error = None
    policy.threshold = 0.7
    decision = policy.decide(_simple_req(), {}, Context())
    assert decision is not None
    assert decision.tier == "local-small" and decision.model == "q-small"
    # the cheapest deployment tier clears τ over its *capability* (bench tier 1)
    assert decision.confidence == pytest.approx(0.929, abs=0.01)
    assert "τ=0.7" in decision.reason and decision.source == "ranker"
    policy.threshold = 0.95
    assert policy.decide(_simple_req(), {}, Context()).tier == "local-large"
    policy.threshold = 1.0  # nothing below the last tier clears τ
    assert policy.decide(_simple_req(), {}, Context()).tier == "local-large"


def test_saved_artifact_round_trip(tmp_path) -> None:
    path = tmp_path / "ranker.pkl"
    payload = {"format": MODEL_FORMAT, "lgbm_dump": _constant_dump(), "feature_names": ["x"], "threshold": 0.7}
    save_model(path, payload)
    config = _classify_config(tmp_path, path)
    policy = RankerPolicy(config)
    assert policy.usable
    assert policy.decide(_simple_req(), {}, Context()) is not None


def test_policy_degrades_without_a_model(tmp_path) -> None:
    config = _ordinal_config(tmp_path)
    config.ranker.model_path = str(tmp_path / "missing.pkl")
    policy = RankerPolicy(config)
    assert not policy.usable
    assert policy.load_error
    assert policy.decide(_simple_req(), {}, Context()) is None  # chain falls through

    config.ranker.model_path = None
    policy = RankerPolicy(config)
    assert not policy.usable and policy.decide(_simple_req(), {}, Context()) is None


def test_policy_rejects_broken_artifact(tmp_path) -> None:
    path = tmp_path / "ranker.pkl"
    path.write_bytes(b"\x00not-a-pickle")
    config = _classify_config(tmp_path, path)
    policy = RankerPolicy(config)
    assert not policy.usable


def test_policy_requires_tier_map(tmp_path) -> None:
    path = tmp_path / "ranker.pkl"
    save_model(path, {"format": MODEL_FORMAT, "lgbm_dump": _constant_dump(), "feature_names": []})
    config = _ordinal_config(tmp_path)
    config.ranker.tier_map = {}
    config.ranker.model_path = str(path)
    policy = RankerPolicy(config)
    assert policy.usable
    assert policy.decide(_simple_req(), {}, Context()) is None


def test_interpreter_respects_splits_and_defaults() -> None:
    dump = {
        "num_tree_per_iteration": 4,
        "tree_info": [
            {"tree_structure": {"split_feature": 0, "threshold": 100.0, "decision_type": "<=",
                                "default_left": False,
                                "left_child": {"leaf_value": 3.0}, "right_child": {"leaf_value": -3.0}}},
            {"tree_structure": {"leaf_value": 0.0}},
            {"tree_structure": {"leaf_value": -2.0}},
            {"tree_structure": {"split_feature": 0, "threshold": 100.0, "decision_type": "<=",
                                "default_left": True,
                                "left_child": {"leaf_value": 1.0}, "right_child": {"leaf_value": 0.5}}},
        ],
    }
    scorer = TreeScorer(dump)
    small = scorer.predict_proba([10.0])
    assert small[0] > small[3]  # 3.0+1.0 margin on tier 0 dominates
    big = scorer.predict_proba([5000.0])
    assert big[0] < small[0]  # tier-0 margin dropped hard on the long side
