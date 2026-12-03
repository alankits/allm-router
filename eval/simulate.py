"""Simulation replay for contextual bandit learning (Phase 4, PLAN section 11).

Replays recorded trajectories where the ground-truth sufficient tier is known:
- Oracle success rule: chosen tier t >= label counts as success; t < label is under-routing.
- Reward: success - λ * normalized_cost.
- Experiments:
  1. Learning curve: cumulative savings and under-routing over steps (Bandit vs Fixed Ranker).
  2. Distribution shift: evaluate how the bandit adapts when traffic shifts across benchmark domains.
  3. Reward noise: randomly flip 10-30% of rewards to measure degradation rate.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.baselines import AlwaysCheapest, AlwaysFrontier, RulesBaseline
from eval.datasets import load_dataset
from eval.features import features_for_record
from eval.metrics import DEFAULT_TIER_COSTS, route_metrics
from router.config import (
    BanditConfig,
    LogConfig,
    RankerConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.policy.bandit import BanditPolicy
from router.policy.ranker import RankerPolicy

TIER_NAME_TO_INT = {"tier-0": 0, "tier-1": 1, "tier-2": 2, "tier-3": 3}
INT_TO_TIER_NAME = {v: k for k, v in TIER_NAME_TO_INT.items()}


def make_eval_router_config(
    algorithm: str = "linucb",
    alpha: float = 0.5,
    exploration_rate: float = 0.05,
    shadow: bool = False,
    model_path: str = "eval/reports/ranker.pkl",
) -> RouterConfig:
    """Config with 4 benchmark tiers corresponding to tiers 0-3."""
    tiers = {
        "tier-0": TierConfig("tier-0", "mock", "model-0", "http://localhost/v1"),
        "tier-1": TierConfig("tier-1", "mock", "model-1", "http://localhost/v1"),
        "tier-2": TierConfig("tier-2", "mock", "model-2", "http://localhost/v1"),
        "tier-3": TierConfig("tier-3", "mock", "model-3", "http://localhost/v1"),
    }
    return RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers=tiers,
        routing=RoutingConfig(default_tier="tier-0"),
        aliases={"auto": None},
        ranker=RankerConfig(
            enabled=True,
            model_path=model_path if Path(model_path).exists() else None,
            threshold=0.7,
            tier_map={0: "tier-0", 1: "tier-1", 2: "tier-2", 3: "tier-3"},
        ),
        bandit=BanditConfig(
            enabled=True,
            shadow=shadow,
            algorithm=algorithm,
            alpha=alpha,
            exploration_rate=exploration_rate,
            lambda_cost=0.15,
        ),
    )


@dataclass
class SimulationStepResult:
    step: int
    label: int
    chosen_tier: int
    success: bool
    under_routed: bool
    cost: float
    reward: float


def simulate_policy(
    records: list[Any],
    policy_name: str,
    cfg: RouterConfig,
    noise_rate: float = 0.0,
    seed: int = 42,
) -> tuple[list[SimulationStepResult], dict[str, Any]]:
    """Replay records through a policy and collect step-by-step metrics."""
    rng = random.Random(seed)
    bandit: BanditPolicy | None = None
    ranker = RankerPolicy(cfg)

    if policy_name in {"bandit-linucb", "bandit-thompson"}:
        bandit = BanditPolicy(cfg, ranker=ranker, seed=seed)

    rules = RulesBaseline()
    frontier = AlwaysFrontier()
    cheapest = AlwaysCheapest()

    results: list[SimulationStepResult] = []
    labels: list[int] = []
    chosen_tiers: list[int] = []

    for idx, rec in enumerate(records):
        feats = getattr(rec, "feats", None) or features_for_record(rec)
        label = int(rec.extra.get("tier", 0))
        labels.append(label)

        # Decide tier
        if policy_name.startswith("bandit"):
            assert bandit is not None
            arm_name, _ = bandit.select_arm(feats)
            c = TIER_NAME_TO_INT.get(arm_name, 0)
        elif policy_name == "ranker":
            sel = ranker.select(feats)
            c = TIER_NAME_TO_INT.get(sel[0], 0) if sel else 0
        elif policy_name == "rules":
            c = rules.route(idx, feats)
        elif policy_name == "always-frontier":
            c = frontier.route(idx, feats)
        elif policy_name == "always-cheapest":
            c = cheapest.route(idx, feats)
        else:
            raise ValueError(f"unknown policy {policy_name}")

        chosen_tiers.append(c)

        # Oracle evaluation: c >= label means sufficient capability
        success = c >= label
        under_routed = c < label
        cost = DEFAULT_TIER_COSTS[c]
        norm_cost = cost / max(DEFAULT_TIER_COSTS.values())

        # Step reward: success - lambda * norm_cost
        reward = (1.0 if success else 0.0) - cfg.bandit.lambda_cost * norm_cost

        # Reward noise injection (if any)
        if noise_rate > 0.0 and rng.random() < noise_rate:
            reward = -reward

        # If bandit, perform online update
        if bandit is not None:
            chosen_arm = INT_TO_TIER_NAME[c]
            bandit.update(chosen_arm, feats, reward)

        results.append(
            SimulationStepResult(
                step=idx,
                label=label,
                chosen_tier=c,
                success=success,
                under_routed=under_routed,
                cost=cost,
                reward=reward,
            )
        )

    metrics = route_metrics(labels, chosen_tiers, policy=policy_name)
    return results, metrics.as_dict()


def run_learning_curve(
    records: list[Any],
    cfg: RouterConfig,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare cumulative metrics of Bandit vs Ranker vs Baselines."""
    policies = ["always-frontier", "rules", "ranker", "bandit-linucb", "bandit-thompson"]
    summary: dict[str, Any] = {}
    for pol in policies:
        _, m = simulate_policy(records, pol, cfg, seed=seed)
        summary[pol] = m
    return summary


def run_distribution_shift(
    records: list[Any],
    cfg: RouterConfig,
    seed: int = 42,
) -> dict[str, Any]:
    """Demonstrate adaptation under traffic shift.

    Splits records into Phase 1 (source A, e.g. first 60%) and Phase 2 (source B, remaining 40%).
    Measures performance in Phase 2 for Fixed Ranker vs Bandit that learned during Phase 1.
    """
    n = len(records)
    split_idx = int(0.6 * n)
    phase1_recs = records[:split_idx]
    phase2_recs = records[split_idx:]

    # Fixed ranker on phase 2
    _, ranker_m = simulate_policy(phase2_recs, "ranker", cfg, seed=seed)

    # Bandit pre-trained on phase 1, then evaluated on phase 2
    ranker = RankerPolicy(cfg)
    bandit = BanditPolicy(cfg, ranker=ranker, seed=seed)

    # Online train on phase 1
    for rec in phase1_recs:
        feats = getattr(rec, "feats", None) or features_for_record(rec)
        label = int(rec.extra.get("tier", 0))
        arm, _ = bandit.select_arm(feats)
        c = TIER_NAME_TO_INT.get(arm, 0)
        success = c >= label
        cost = DEFAULT_TIER_COSTS[c] / 45.0
        r = (1.0 if success else 0.0) - cfg.bandit.lambda_cost * cost
        bandit.update(arm, feats, r)

    # Replay on phase 2 with adapted bandit
    phase2_labels: list[int] = []
    phase2_chosen: list[int] = []
    for rec in phase2_recs:
        feats = getattr(rec, "feats", None) or features_for_record(rec)
        label = int(rec.extra.get("tier", 0))
        phase2_labels.append(label)
        arm, _ = bandit.select_arm(feats)
        c = TIER_NAME_TO_INT.get(arm, 0)
        phase2_chosen.append(c)
        success = c >= label
        cost = DEFAULT_TIER_COSTS[c] / 45.0
        r = (1.0 if success else 0.0) - cfg.bandit.lambda_cost * cost
        bandit.update(arm, feats, r)

    bandit_m = route_metrics(phase2_labels, phase2_chosen, policy="adapted-bandit-linucb").as_dict()

    return {
        "phase2_steps": len(phase2_recs),
        "fixed_ranker": ranker_m,
        "adapted_bandit": bandit_m,
    }


def run_noise_experiment(
    records: list[Any],
    cfg: RouterConfig,
    noise_rates: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3),
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate bandit robustness to noisy outcome rewards."""
    results: dict[str, Any] = {}
    for rate in noise_rates:
        _, m = simulate_policy(records, "bandit-linucb", cfg, noise_rate=rate, seed=seed)
        results[f"noise_{int(rate*100)}pct"] = m
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate bandit replay on recorded trajectories.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ranker-path", default="eval/reports/ranker.pkl")
    parser.add_argument("--out-dir", default="eval/reports")
    args = parser.parse_args()

    records = load_dataset("twinrouterbench")
    cfg = make_eval_router_config(model_path=args.ranker_path)

    print(f"Loaded {len(records)} TwinRouterBench records for simulation replay.")
    print("Running learning curve comparison...")
    curve = run_learning_curve(records, cfg, seed=args.seed)

    print("Running distribution shift experiment...")
    shift = run_distribution_shift(records, cfg, seed=args.seed)

    print("Running reward noise robustness experiment...")
    noise = run_noise_experiment(records, cfg, seed=args.seed)

    report = {
        "claim_label": "[SIM]",
        "n_records": len(records),
        "learning_curve": curve,
        "distribution_shift": shift,
        "noise_robustness": noise,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "simulation_report.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"Simulation report written to {out_file}")


if __name__ == "__main__":
    main()
