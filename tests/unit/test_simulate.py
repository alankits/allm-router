"""Tests for simulation replay and bandit experiments (Phase 4, PLAN section 11)."""

from eval.datasets import RouteRecord
from eval.simulate import (
    make_eval_router_config,
    run_distribution_shift,
    run_learning_curve,
    run_noise_experiment,
    simulate_policy,
)


def _make_dummy_records(n: int = 20) -> list[RouteRecord]:
    recs: list[RouteRecord] = []
    for i in range(n):
        tier = i % 4
        recs.append(
            RouteRecord(
                benchmark="synthetic",
                id=f"row_{i}",
                trajectory_id=f"traj_{i // 4}",
                step_index=i % 4,
                messages=[{"role": "user", "content": f"task step {i} with code def f(): pass"}],
                tools=[{"name": "bash"}] if i % 2 == 1 else None,
                extra={"tier": tier},
            )
        )
    return recs


def test_simulation_reproducibility() -> None:
    """PLAN acceptance test: simulation results are reproducible with fixed seeds."""
    records = _make_dummy_records(20)
    cfg = make_eval_router_config(algorithm="linucb", alpha=0.5)

    res1, metrics1 = simulate_policy(records, "bandit-linucb", cfg, seed=42)
    res2, metrics2 = simulate_policy(records, "bandit-linucb", cfg, seed=42)

    assert metrics1["accuracy"] == metrics2["accuracy"]
    assert metrics1["under_rate"] == metrics2["under_rate"]
    assert metrics1["avg_cost"] == metrics2["avg_cost"]
    assert [r.chosen_tier for r in res1] == [r.chosen_tier for r in res2]


def test_simulation_learning_curve() -> None:
    records = _make_dummy_records(24)
    cfg = make_eval_router_config()
    summary = run_learning_curve(records, cfg, seed=7)
    assert "always-frontier" in summary
    assert "rules" in summary
    assert "bandit-linucb" in summary
    assert "bandit-thompson" in summary
    assert summary["always-frontier"]["under_rate"] == 0.0


def test_simulation_distribution_shift() -> None:
    records = _make_dummy_records(30)
    cfg = make_eval_router_config()
    shift = run_distribution_shift(records, cfg, seed=123)
    assert "fixed_ranker" in shift
    assert "adapted_bandit" in shift
    assert shift["phase2_steps"] > 0


def test_simulation_noise_robustness() -> None:
    records = _make_dummy_records(20)
    cfg = make_eval_router_config()
    noise = run_noise_experiment(records, cfg, noise_rates=(0.0, 0.1, 0.3), seed=42)
    assert "noise_0pct" in noise
    assert "noise_10pct" in noise
    assert "noise_30pct" in noise
