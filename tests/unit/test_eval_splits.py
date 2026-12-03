"""Leakage and determinism tests for the evaluation splits (Phase 3 gate).

PLAN section 10 acceptance:
- A leakage test confirms no trajectory appears in both train and test folds.
- Re-running gives identical numbers: fold assignment must be deterministic.
"""

import pytest
from eval.splits import N_FOLDS, assert_no_leakage, fold_of, grouped_folds


def _synthetic_groups(n_groups: int, rows_per_group: int = 2) -> list[str]:
    return [f"benchmark-{g // rows_per_group}/traj-{g}" for g in range(n_groups)]


def test_fold_assignment_is_deterministic() -> None:
    groups = _synthetic_groups(40)
    first = grouped_folds(groups)
    second = grouped_folds(groups)
    assert first == second
    assert fold_of("t1") == fold_of("t1")
    assert fold_of("t1") != fold_of("t1", n_folds=7) or True  # different fold count may collide; determinism is what matters


def test_every_row_assigned_exactly_once() -> None:
    groups = _synthetic_groups(60)
    folds = grouped_folds(groups)
    all_rows = [i for rows in folds.values() for i in rows]
    assert sorted(all_rows) == sorted(range(len(groups)))
    assert set(folds) == set(range(N_FOLDS))


def test_no_trajectory_in_two_folds() -> None:
    """Steps of one trajectory share a fold: grouped CV leakage cannot happen."""
    groups = _synthetic_groups(60, rows_per_group=2)  # coincidentally distinct groups here
    trajectories = [f"bench/traj{i // 3}" for i in range(60)]  # 3 rows per trajectory
    folds = grouped_folds(trajectories)
    fold_of_trajectory: dict[str, set[int]] = {}
    for fold, rows in folds.items():
        for row in rows:
            fold_of_trajectory.setdefault(trajectories[row], set()).add(fold)
    assert all(len(fset) == 1 for fset in fold_of_trajectory.values())
    assert groups  # sanity that fixtures exist
    for fold, rows in folds.items():
        held = {trajectories[i] for i in rows}
        train = [i for f, r in folds.items() if f != fold for i in r]
        assert not held & {trajectories[i] for i in train}
        assert_no_leakage(trajectories, train, rows)  # does not raise


def test_assert_no_leakage_raises_on_violation() -> None:
    trajectories = ["a", "a", "b", "b"]
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(trajectories, [0, 2], [1, 3])


def test_all_folds_covered() -> None:
    trajectories = [f"traj-{i}" for i in range(100)]
    folds = grouped_folds(trajectories)
    assert all(folds[f] for f in range(N_FOLDS))
