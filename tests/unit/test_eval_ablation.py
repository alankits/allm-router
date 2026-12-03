"""Acceptance tests for the offline evaluation (PLAN section 10), on a
synthetic TwinRouterBench-shaped dataset with a known latent routing rule.

- The ablation table shows prompt-only vs step-aware side by side; the step
  signal (tool churn) is invisible to the prompt-only feature set.
- A leakage test confirms no trajectory appears in both train and test folds.
- Re-running gives identical numbers (fixed seeds, deterministic LightGBM).
- A real LightGBM artifact round-trips into the serving-side RankerPolicy.
"""

import json

import pytest

lgm = pytest.importorskip("lightgbm")  # the eval dependency group must be installed

from eval.baselines import AlwaysCheapest, RulesBaseline  # noqa: E402
from eval.datasets import RouteRecord  # noqa: E402
from eval.features import FEATURE_SETS  # noqa: E402
from eval.offline_eval import build_features, cross_validate  # noqa: E402
from eval.ranker import save_ranker_artifact, train_ranker  # noqa: E402
from eval.splits import assert_no_leakage, grouped_folds  # noqa: E402

from router.config import RankerConfig, RouterConfig, TierConfig  # noqa: E402
from router.core.types import Context  # noqa: E402
from router.policy.ranker import RankerPolicy  # noqa: E402

COSTS = {0: 1.0, 1: 3.0, 2: 12.0, 3: 45.0}


def _latent_tier(tokens: int, tool_calls: int) -> int:
    tier = 0
    if tokens > 3000:
        tier = 3
    elif tokens > 750:
        tier = 2
    elif tokens > 250:
        tier = 1
    if tool_calls > 1 and tier < 3:
        tier += 1
    return min(3, tier)


def _make_dataset(n_groups: int = 80, rows_per_group: int = 3) -> list[RouteRecord]:
    """Agent steps: context grows along a trajectory; tool churn escalates tier."""
    records: list[RouteRecord] = []
    for g in range(n_groups):
        traj = f"bench{g % 4}/traj{g}"
        for s in range(rows_per_group):
            tokens = 150 * (s + 1) + 80 * (g % 5)
            tool_calls = (g + s) % 4  # 3+ tool calls escalate the needed tier
            messages = [
                {"role": "user", "content": " ".join(["word"] * max(10, tokens // 4))},
                {"role": "assistant", "content": "done"},
            ]
            records.append(
                RouteRecord(
                    benchmark=f"bench{g % 4}",
                    id=f"{traj}__step{s}",
                    trajectory_id=traj,
                    step_index=s,
                    messages=messages,
                    tools=None,
                    extra={"tier": _latent_tier(tokens, tool_calls), "tokens": tokens, "tool_calls": tool_calls},
                )
            )
    return records


def _injected_feats(records: list[RouteRecord]) -> dict[int, dict]:
    """The live feature dict per row, with the generator's latent values injected.

    step_features() estimates context_tokens from text length (±4 chars/token);
    injecting the generator's exact values keeps the latent rule learnable and
    makes the ablation (prompt-only cannot see tool churn) unambiguous.
    """
    feats = build_features(records)[0]
    for i, record in enumerate(records):
        feats[i]["context_tokens"] = float(record.extra["tokens"])
        feats[i]["n_tool_calls"] = float(record.extra["tool_calls"])
    return feats


def _labels(records: list[RouteRecord]) -> dict[int, int]:
    return {i: r.extra["tier"] for i, r in enumerate(records)}


@pytest.fixture()
def cv_setup():
    records = _make_dataset()
    feats = _injected_feats(records)
    labels = _labels(records)
    folds = grouped_folds([r.trajectory_id for r in records])
    import eval.offline_eval as offline

    previous = offline.TAUS
    offline.TAUS = (0.7,)
    yield records, feats, labels, folds, offline
    offline.TAUS = previous


def test_ablation_step_aware_beats_prompt_only(cv_setup) -> None:
    records, feats, labels, folds, offline = cv_setup
    results = cross_validate(records, folds, feats, labels, COSTS)

    step = next(row for name, row in results.items() if name.startswith("step-aware"))
    prompt = next(row for name, row in results.items() if name.startswith("prompt-only"))

    # Directionality only, never tuned numbers: the step signal is
    # only available to the step-aware model.
    assert "n_tool_calls" in FEATURE_SETS["step"]
    assert "n_tool_calls" not in FEATURE_SETS["prompt"]
    assert step["accuracy"] > prompt["accuracy"], (step, prompt)
    assert step["under_rate"] < prompt["under_rate"], (step, prompt)


def test_ranker_beats_baselines_on_under_routing(cv_setup) -> None:
    records, feats, labels, folds, offline = cv_setup
    results = cross_validate(records, folds, feats, labels, COSTS)
    step = next(row for name, row in results.items() if name.startswith("step-aware"))
    assert step["under_rate"] < results["always-cheapest"]["under_rate"]
    assert step["under_rate"] < results["random"]["under_rate"]
    assert step["under_rate"] <= results["phase0-rules"]["under_rate"] + 0.001
    assert step["savings_vs_frontier"] > 0.0  # cheaper than always-frontier


def test_no_trajectory_in_both_sides_of_cv(cv_setup) -> None:
    records, _, _, folds, _ = cv_setup
    trajectories = [r.trajectory_id for r in records]
    for fold, test_rows in folds.items():
        train_rows = [i for f, rows in folds.items() if f != fold for i in rows]
        assert_no_leakage(trajectories, train_rows, test_rows)


def test_cross_validation_numbers_reproduce(cv_setup) -> None:
    records, feats, labels, _, offline = cv_setup
    first = cross_validate(records, grouped_folds([r.trajectory_id for r in records]), feats, labels, COSTS)
    second = cross_validate(records, grouped_folds([r.trajectory_id for r in records]), feats, labels, COSTS)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_rules_baseline_misses_the_step_escalation(cv_setup) -> None:
    """Static Phase 0 rules cannot see tool-churn escalation mid-session.

    On traffic where the needed tier rises with steps (the exact pattern the
    plan says step-aware routing exists for), the rules' exact-match rate is
    low while the ablation tests below show the ranker recovering it.
    """
    records, feats, labels, _, _ = cv_setup
    rules = RulesBaseline()
    exact = sum(1 for i, r in enumerate(records) if rules.route(i, feats[i]) == labels[i])
    assert exact / len(records) < 0.5


def test_always_cheapest_under_routes_heavily(cv_setup) -> None:
    records, _, labels, _, _ = cv_setup
    cheapest = AlwaysCheapest()
    under = sum(1 for i, r in enumerate(records) if cheapest.route(i, {}) < labels[i])
    assert under / len(records) >= 0.3


def test_artifact_round_trip_to_serving_policy(cv_setup, tmp_path) -> None:
    records, feats, labels, _, _ = cv_setup
    ranker = train_ranker(list(range(len(records))), feats, labels, "step", threshold=0.7)
    path = tmp_path / "ranker.pkl"
    save_ranker_artifact(path, ranker, training_config={"seed": 0})

    config = RouterConfig(
        server=None,
        log=None,
        tiers={
            "local-small": TierConfig(name="local-small", provider="ollama", model="m-low", base_url="x"),
            "local-large": TierConfig(name="local-large", provider="ollama", model="m-high", base_url="x"),
        },
        routing=type("R", (), {"default_tier": "local-small"})(),
        aliases={"auto": None},
        ranker=RankerConfig(
            enabled=True,
            model_path=str(path),
            threshold=0.7,
            tier_map={0: "local-small", 1: "local-small", 2: "local-large", 3: "local-large"},
        ),
    )
    policy = RankerPolicy(config)
    assert policy.usable

    def serving_tier(t: int) -> str:
        return "local-large" if t in (2, 3) else "local-small"

    for row in range(0, len(records), 11):
        eval_tier, _sufficiency = ranker.choose(feats[row])
        decision = policy.decide(None, feats[row], Context())
        assert decision is not None
        # The serving policy's τ rule over the same dump must land on the same
        # deployment tier the eval-side rule chose for the benchmark tier.
        assert decision.tier == serving_tier(eval_tier), (row, eval_tier, decision.tier)
