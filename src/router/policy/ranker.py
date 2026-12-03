"""Ranker policy (Phase 3): the trained offline ranker as the default brain.

Trained in `eval/` (LightGBM on step + text features over TwinRouterBench's
step labels), served here as a plain decision rule over the predicted
probabilities: pick the cheapest benchmark tier that is predicted sufficient
with probability at least τ (`router.ranker.threshold`). τ is the user's
quality-versus-cost dial and produces the reason sentence (PLAN section 10).

The serving path has no LightGBM dependency: `eval/ranker.py` stores the
booster's `dump_model()` tree structure in the artifact, and the small
interpreter below evaluates those trees in pure Python (multiclass margins →
softmax → per-class probabilities → the τ rule on sufficiency P(label ≤ t)).
A missing or unloadable model file returns None and lets the rest of the
chain decide — the router still works without a ranker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision

MODEL_FORMAT = 1  # artifact schema version; bump when the payload shape changes

def _validate_node(node: Any, n_features: int) -> None:
    if not isinstance(node, dict):
        raise ValueError("invalid LightGBM tree node")
    if "leaf_value" in node:
        if not isinstance(node["leaf_value"], (int, float)):
            raise ValueError("invalid leaf_value")
        return
    required = ("split_feature", "threshold", "left_child", "right_child")
    if any(key not in node for key in required):
        raise ValueError("invalid split node")
    if not isinstance(node["split_feature"], int) or not 0 <= node["split_feature"] < n_features:
        raise ValueError("split_feature outside feature_names")
    if not isinstance(node["threshold"], (int, float)):
        raise ValueError("invalid split threshold")
    _validate_node(node["left_child"], n_features)
    _validate_node(node["right_child"], n_features)


def save_model(path: str | Path, payload: dict[str, Any]) -> None:
    """Persist a trained ranker (see eval/ranker.py: producer of this format)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _validate_payload(payload)
    Path(path).write_text(json.dumps(payload, allow_nan=False))


def load_model(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    _validate_payload(payload)
    return payload

def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict) or payload.get("format") != MODEL_FORMAT:
        raise ValueError("unsupported ranker model artifact")
    dump = payload.get("lgbm_dump")
    names = payload.get("feature_names")
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise ValueError("invalid feature_names")
    if not isinstance(dump, dict) or not isinstance(dump.get("tree_info"), list):
        raise ValueError("invalid lgbm_dump")
    n_per_iter = dump.get("num_tree_per_iteration")
    if not isinstance(n_per_iter, int):
        raise ValueError("invalid num_tree_per_iteration")
    if n_per_iter < 2:  # a ranker is always multiclass over tiers
        raise ValueError("expected a multiclass dump (num_tree_per_iteration >= 2)")
    trees = dump["tree_info"]
    if not trees or len(trees) % n_per_iter:
        raise ValueError("invalid tree_info count")
    for tree in trees:
        if not isinstance(tree, dict) or "tree_structure" not in tree:
            raise ValueError("invalid tree_info entry")
        _validate_node(tree["tree_structure"], len(names))


def _eval_tree(node: dict[str, Any], x: list[float]) -> float:
    """Evaluate one dumped LightGBM tree structure on a dense feature vector."""
    if "leaf_value" in node:
        return float(node["leaf_value"])
    feature = int(node["split_feature"])
    threshold = float(node["threshold"])
    go_left: bool
    if feature >= len(x):  # feature missing at serve time -> use the dumped default
        go_left = bool(node.get("default_left", True))
    else:
        decision = node.get("decision_type", "<=")
        value = x[feature]
        missing_type = node.get("missing_type", "None")
        if missing_type != "None" and value is None:
            go_left = bool(node.get("default_left", True))
        elif decision == "<=":
            go_left = value <= threshold
        elif decision == "==":
            go_left = abs(value - threshold) < 1e-35
        elif decision == "<":
            go_left = value < threshold
        elif decision == ">":
            go_left = value > threshold
        elif decision == ">=":
            go_left = value >= threshold
        elif decision == "!=":
            go_left = abs(value - threshold) >= 1e-35
        else:  # unknown categorical split -> dumped default direction
            go_left = bool(node.get("default_left", True))
    return _eval_tree(node["left_child" if go_left else "right_child"], x)


class TreeScorer:
    """Pure-Python scorer for a dumped LightGBM multiclass model."""

    def __init__(self, dump: dict[str, Any]) -> None:
        self.n_classes = int(dump.get("num_tree_per_iteration", 1))
        trees = dump.get("tree_info", [])
        self.trees_by_class: list[list[dict[str, Any]]] = [[] for _ in range(self.n_classes)]
        for index, tree in enumerate(trees):
            self.trees_by_class[index % self.n_classes].append(tree["tree_structure"])

    def predict_proba(self, x: list[float]) -> list[float]:
        margins = [sum(_eval_tree(tree, x) for tree in trees) for trees in self.trees_by_class]
        top = max(margins)
        exps = [2.718281828459045 ** (m - top) for m in margins]
        total = sum(exps) or 1.0
        return [e / total for e in exps]


class RankerPolicy:
    """Chain position: privacy -> sticky -> **ranker** -> rules -> fallback."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self.threshold = config.ranker.threshold
        self.scorer: TreeScorer | None = None
        self.feature_names: list[str] = []
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        path = self.config.ranker.model_path
        if not path:
            self.load_error = "no ranker model_path configured"
            return
        try:
            payload = load_model(path)
            self.scorer = TreeScorer(payload["lgbm_dump"])
            self.feature_names = list(payload["feature_names"])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.load_error = f"ranker model unusable: {exc}"
            self.scorer = None

    @property
    def usable(self) -> bool:
        return self.scorer is not None

    def _feats_for_model(self, feats: dict[str, Any]) -> list[float]:
        """Feature vector in training order; missing features get 0.0 (median-free, deterministic)."""
        return [float(feats.get(name, 0.0) or 0.0) for name in self.feature_names]

    def tier_groups(self) -> list[tuple[str, int, int]]:
        """Deployment tiers, cheapest first: (tier_name, capability, rank_order).

        capability = the strongest benchmark tier the deployment tier may serve;
        rank_order = its weakest bench tier (how cheap it is).
        """
        groups: dict[str, list[int]] = {}
        for bench_tier, tier_name in self.config.ranker.tier_map.items():
            groups.setdefault(tier_name, []).append(bench_tier)
        ordered = sorted(groups.items(), key=lambda item: min(item[1]))
        return [(name, max(keys), min(keys)) for name, keys in ordered]

    def sufficiency_card(self, probs: list[float]) -> list[tuple[str, int, int, float]]:
        """Per deployment tier: (name, capability, rank_order, P(sufficient)).

        Difficulty labels mean "the cheapest tier that worked": a capability c
        is sufficient iff the label is at most c, so P(sufficient) = P(label <= c).
        """
        return [
            (name, capability, order, sum(probs[: capability + 1]))
            for name, capability, order in self.tier_groups()
            if capability < len(probs)
        ]

    def select(self, feats: dict[str, Any]) -> tuple[str, int, list[tuple[str, int, int, float]], list[float]] | None:
        """The τ decision rule: cheapest tier whose sufficiency clears τ.

        Returns (tier_name, capability, full card, probabilities), or None when
        the ranker is unusable or the map references unknown config tiers.
        """
        if not self.usable:
            return None
        card = self.sufficiency_card(self.scorer.predict_proba(self._feats_for_model(feats)))
        candidates = [c for c in card if c[0] in self.config.tiers]
        if not candidates:
            return None
        chosen = next((c for c in candidates if c[3] >= self.threshold), candidates[-1])
        return chosen[0], chosen[1], candidates, card

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        # Honour explicit model requests (e.g. pinned by the agent) rather than overriding
        if req is not None and req.requested_model not in self.config.aliases and req.requested_model != "auto":
            for tier in self.config.tiers.values():
                if req.requested_model in {tier.model, tier.name}:
                    return None

        selection = self.select(feats)
        if selection is None:
            return None
        tier_name, _capability, candidates, _probs = selection
        p = next(suff for name, _cap, _order, suff in candidates if name == tier_name)
        tier = self.config.tiers[tier_name]
        reason = (
            f"ranker: cheapest tier predicted sufficient with {p:.0%} confidence "
            f"(quality bar τ={self.threshold:g})"
        )
        card = {name: round(suff, 4) for name, _cap, _order, suff in candidates}
        return Decision(
            model=tier.model,
            tier=tier.name,
            source="ranker",
            reason=reason,
            confidence=round(p, 4),
            features={**feats, "ranker_sufficiency": card},
        )


def decision_card_json(probs: dict[int, float]) -> str:
    """Compact JSON of the per-tier sufficiency probabilities, for the decision page."""
    return json.dumps({str(t): round(p, 4) for t, p in sorted(probs.items())})
