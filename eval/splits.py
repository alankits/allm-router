"""Leakage-safe evaluation splits (PLAN section 10, step 6).

Grouped cross-validation by trajectory: no step from the same task appears in
both train and test folds. Fold assignment is a hash of the group id, so the
split is deterministic and identical on every run (reproducible reports).
"""

from __future__ import annotations

import hashlib

N_FOLDS = 5


def fold_of(trajectory_id: str, n_folds: int = N_FOLDS) -> int:
    """Deterministic fold index for a trajectory group."""
    digest = hashlib.sha1(trajectory_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n_folds


def grouped_folds(
    trajectory_ids: list[str],
    n_folds: int = N_FOLDS,
) -> dict[int, list[int]]:
    """Map fold -> row indices, grouping every step of a trajectory in one fold."""
    folds: dict[int, list[int]] = {k: [] for k in range(n_folds)}
    for row, group in enumerate(trajectory_ids):
        folds[fold_of(group, n_folds)].append(row)
    return folds


def assert_no_leakage(
    trajectory_ids: list[str],
    train_rows: list[int],
    test_rows: list[int],
) -> None:
    """Raise if any trajectory appears on both sides of the split."""
    train_groups = {trajectory_ids[i] for i in train_rows}
    test_groups = {trajectory_ids[i] for i in test_rows}
    shared = train_groups & test_groups
    if shared:
        raise AssertionError(f"leakage: {len(shared)} trajectory groups in both train and test: {sorted(shared)[:5]}")
