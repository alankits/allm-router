"""The cold-start step-aware ranker (PLAN section 10, step 5).

LightGBM multiclass over step + text features, predicting the benchmark label
tier (0-3 = the cheapest tier that was sufficient). The decision rule picks
the **cheapest tier whose predicted sufficiency probability clears τ**:
P(sufficient at t) = P(label <= t). τ is the quality-versus-cost dial and the
reason sentence comes straight from it.

Trained artifacts are saved in the serving-side artifact format
(`.router.policy.ranker.save_model`): the booster's `dump_model()` dict plus
feature names, so Live serving needs no LightGBM dependency. Predictions in
this module go through the same pure-Python `TreeScorer` used at serve time —
offline metrics cannot drift from served behaviour.

Variants:
- feature_set "step"   — prompt + step features (the full ranker)
- feature_set "prompt" — the prompt-only ablation (no session/step signals)
"""

from __future__ import annotations

from typing import Any

from eval.features import FEATURE_SETS, feature_vector
from router.policy.ranker import TreeScorer, save_model

# Small, shallow, fully deterministic: 970 rows overfit easily (PLAN section 10
# failure point), and fixed seeds must give reproducible numbers.
LGBM_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 4,
    "n_estimators": 120,
    "learning_rate": 0.08,
    "num_leaves": 15,
    "min_data_in_leaf": 15,
    "verbosity": -1,
    "seed": 0,
    "deterministic": True,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "n_jobs": 1,
}


class TrainedRanker:
    """A trained LightGBM model plus the τ decision rule, in benchmark tier space."""

    name: str = "ranker"

    def __init__(self, booster: Any, feature_names: tuple[str, ...], threshold: float) -> None:
        self.booster = booster
        self.feature_names = feature_names
        self.threshold = threshold
        self.scorer = TreeScorer(booster.dump_model())

    def probabilities(self, feats: dict[str, Any]) -> list[float]:
        vec = feature_vector(feats, self.feature_names)
        return self.scorer.predict_proba(vec)

    def choose(self, feats: dict[str, Any]) -> tuple[int, float]:
        """(benchmark tier, sufficiency probability at that tier) via the τ rule."""
        probs = self.probabilities(feats)
        for tier in range(len(probs)):
            sufficient = sum(probs[: tier + 1])
            if sufficient >= self.threshold:
                return tier, sufficient
        return len(probs) - 1, 1.0


def train_ranker(
    rows: list[int],
    feats_by_row: dict[int, dict[str, Any]],
    labels_by_row: dict[int, int],
    feature_set: str = "step",
    threshold: float = 0.7,
) -> TrainedRanker:
    """Fit LightGBM on the given rows; raise if lightgbm/deps are missing."""
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError as exc:  # pragma: no cover - env without the eval group
        raise RuntimeError("lightgbm is required: install the project's eval dependency group") from exc
    names = FEATURE_SETS[feature_set]
    x_train = np.asarray([feature_vector(feats_by_row[i], names) for i in rows], dtype=float)
    y_train = np.asarray([labels_by_row[i] for i in rows], dtype=int)
    params = {k: v for k, v in LGBM_PARAMS.items() if k != "n_estimators"}
    booster = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train, feature_name=list(names)),
        num_boost_round=LGBM_PARAMS["n_estimators"],
    )
    ranker = TrainedRanker(booster, names, threshold)
    ranker.name = "step-aware-ranker" if feature_set == "step" else "prompt-only-ranker"
    return ranker


def save_ranker_artifact(
    path: Any,
    ranker: TrainedRanker,
    training_config: dict[str, Any] | None = None,
) -> None:
    """Persist in the serving-side format (predictable without LightGBM)."""
    payload = {
        "format": 1,
        "lgbm_dump": ranker.booster.dump_model(),
        "feature_names": list(ranker.feature_names),
        "threshold": ranker.threshold,
        "training_config": training_config or {},
    }
    save_model(path, payload)
