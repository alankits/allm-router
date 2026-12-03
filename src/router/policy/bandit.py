"""Outcome-based learning bandit policy (Phase 4, PLAN section 11).

LinUCB and Thompson Sampling over tiers, using the same features as the ranker,
with the ranker's prediction as the starting point and safety guardrails:
- Explore only ONE tier down from the ranker's choice.
- Only on low-risk steps (no recent tool errors, stalls, or test failures).
- At a capped exploration rate (e.g. 5%).
- Escalation (upward to stronger tiers) is always allowed.
- Shadow mode (the release default): records the bandit choice next to the
  ranker's choice, but does not alter the served model until verified.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from router.config import RouterConfig, TierConfig
from router.core.types import CanonicalRequest, Context, Decision
from router.policy.ranker import RankerPolicy

BANDIT_FEATURE_NAMES = [
    "context_tokens",
    "turn_index",
    "step_index",
    "requests_since_switch",
    "n_tool_calls",
    "total_tool_calls",
    "tool_errors_last_3",
    "repeated_tool_call",
    "test_failure_markers",
    "has_tools",
    "code_ratio",
    "distinct_files",
]
D_FEATURES = len(BANDIT_FEATURE_NAMES) + 1  # features + bias


def featurize(feats: dict[str, Any]) -> np.ndarray:
    """Map feature dict to a normalized dense vector with bias term."""
    vec = np.zeros(D_FEATURES, dtype=np.float64)
    ctx_tok = float(feats.get("context_tokens", 0) or 0)
    vec[0] = min(1.0, math.log1p(ctx_tok) / 12.0)
    vec[1] = min(1.0, float(feats.get("turn_index", 0) or 0) / 50.0)
    vec[2] = min(1.0, float(feats.get("step_index", 0) or 0) / 50.0)
    vec[3] = min(1.0, float(feats.get("requests_since_switch", 0) or 0) / 20.0)
    vec[4] = min(1.0, float(feats.get("n_tool_calls", 0) or 0) / 10.0)
    vec[5] = min(1.0, float(feats.get("total_tool_calls", 0) or 0) / 50.0)
    vec[6] = min(1.0, float(feats.get("tool_errors_last_3", 0) or 0) / 3.0)
    vec[7] = 1.0 if feats.get("repeated_tool_call") else 0.0
    vec[8] = 1.0 if feats.get("test_failure_markers") else 0.0
    vec[9] = 1.0 if feats.get("has_tools") else 0.0
    vec[10] = max(0.0, min(1.0, float(feats.get("code_ratio", 0.0) or 0.0)))
    vec[11] = min(1.0, float(feats.get("distinct_files", 0) or 0) / 20.0)
    vec[12] = 1.0  # bias
    return vec


def is_low_risk_step(feats: dict[str, Any]) -> bool:
    """Low-risk check per PLAN section 11: no recent tool errors, stalls, or test failures."""
    if int(feats.get("tool_errors_last_3", 0) or 0) > 0:
        return False
    if bool(feats.get("repeated_tool_call", False)):
        return False
    return not bool(feats.get("test_failure_markers", False))


class BanditArm:
    """Maintains ridge regression state for one arm."""

    def __init__(self, name: str, d: int = D_FEATURES) -> None:
        self.name = name
        self.d = d
        self.A = np.eye(d, dtype=np.float64)  # regularization ridge I
        self.b = np.zeros(d, dtype=np.float64)
        self.n_pulls = 0

    @property
    def theta(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def ucb(self, x: np.ndarray, alpha: float) -> float:
        A_inv_x = np.linalg.solve(self.A, x)
        mean = float(np.dot(self.theta, x))
        if alpha <= 0.0:
            return mean
        variance = float(np.dot(x, A_inv_x))
        return mean + alpha * math.sqrt(max(0.0, variance))

    def thompson_score(self, x: np.ndarray, alpha: float, rng: np.random.Generator) -> float:
        A_inv = np.linalg.inv(self.A)
        theta_hat = np.dot(A_inv, self.b)
        if alpha <= 0.0:
            return float(np.dot(theta_hat, x))
        cov = (alpha**2) * A_inv
        # Symmetrize covariance to prevent numerical asymmetry
        cov = (cov + cov.T) / 2.0
        sampled_theta = rng.multivariate_normal(theta_hat, cov)
        return float(np.dot(sampled_theta, x))

    def update(self, x: np.ndarray, reward: float) -> None:
        self.A += np.outer(x, x)
        self.b += reward * x
        self.n_pulls += 1


class BanditPolicy:
    """Contextual Bandit Policy supporting LinUCB and Thompson Sampling."""

    def __init__(
        self,
        config: RouterConfig,
        ranker: RankerPolicy | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.ranker = ranker or RankerPolicy(config)
        self.algorithm = config.bandit.algorithm.lower()
        self.alpha = config.bandit.alpha
        self.exploration_rate = config.bandit.exploration_rate
        self.shadow = config.bandit.shadow
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)

        # Arms corresponding to configured deployment tiers, sorted cheapest first
        self.tier_names = list(config.tiers.keys())
        self.arms: dict[str, BanditArm] = {
            name: BanditArm(name, D_FEATURES) for name in self.tier_names
        }

        # Try to load persisted state if path configured
        if config.bandit.model_path and Path(config.bandit.model_path).exists():
            self.load(config.bandit.model_path)

    def get_ranker_choice(self, feats: dict[str, Any]) -> str:
        """Fallback / prior tier from ranker or default tier."""
        if self.ranker and self.ranker.usable:
            sel = self.ranker.select(feats)
            if sel is not None:
                return sel[0]
        return self.config.routing.default_tier

    def select_arm(
        self,
        feats: dict[str, Any],
        ranker_tier: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Select arm observing PLAN section 11 safety rules:

        1. Explore only ONE tier down from ranker choice.
        2. Only on low-risk steps.
        3. Capped by exploration_rate.
        4. Escalation (>= ranker_tier) always allowed.
        5. If alpha == 0 and exploration_rate == 0, choices equal the ranker's.
        """
        x = featurize(feats)
        base_tier = ranker_tier or self.get_ranker_choice(feats)
        if base_tier not in self.tier_names:
            base_tier = self.tier_names[0]

        ranker_idx = self.tier_names.index(base_tier)

        # Sanity check: when exploration is zero, strictly return the ranker's choice
        if self.alpha <= 0.0 and self.exploration_rate <= 0.0:
            return base_tier, {
                "base_tier": base_tier,
                "explored_down": False,
                "scores": {name: 0.0 for name in self.tier_names},
                "allowed_arms": [base_tier],
            }

        is_low_risk = is_low_risk_step(feats)
        allowed_arms: list[str] = []

        # Arms >= ranker_idx (escalation or matching ranker) are ALWAYS allowed
        for idx in range(ranker_idx, len(self.tier_names)):
            allowed_arms.append(self.tier_names[idx])

        # Downward exploration: only 1 tier down (ranker_idx - 1), low-risk only, capped rate
        explored_down = False
        if ranker_idx > 0 and is_low_risk:
            roll = self.py_rng.random()
            if roll < self.exploration_rate:
                allowed_arms.append(self.tier_names[ranker_idx - 1])
                explored_down = True

        # Score allowed arms
        scores: dict[str, float] = {}
        for name in allowed_arms:
            arm = self.arms[name]
            if self.algorithm == "thompson":
                scores[name] = arm.thompson_score(x, self.alpha, self.rng)
            else:  # linucb default
                scores[name] = arm.ucb(x, self.alpha)

        # Best arm among allowed
        chosen_arm = max(allowed_arms, key=lambda a: scores[a])

        details = {
            "base_tier": base_tier,
            "ranker_idx": ranker_idx,
            "is_low_risk": is_low_risk,
            "explored_down": explored_down,
            "allowed_arms": allowed_arms,
            "scores": scores,
        }
        return chosen_arm, details

    def decide(
        self,
        req: CanonicalRequest,
        feats: dict[str, Any],
        ctx: Context,
    ) -> Decision | None:
        """Policy decide method. In shadow mode, records choice but returns None."""
        if not self.config.bandit.enabled:
            return None

        # Honour explicit model requests
        if req.requested_model not in self.config.aliases and req.requested_model != "auto":
            for tier in self.config.tiers.values():
                if req.requested_model in {tier.model, tier.name}:
                    return None

        ranker_tier = self.get_ranker_choice(feats)
        chosen_tier_name, details = self.select_arm(feats, ranker_tier=ranker_tier)
        chosen_tier: TierConfig = self.config.tiers[chosen_tier_name]

        reason = (
            f"bandit ({self.algorithm}): selected {chosen_tier_name} "
            f"(base={ranker_tier}, explored_down={details['explored_down']})"
        )

        decision = Decision(
            model=chosen_tier.model,
            tier=chosen_tier_name,
            source="bandit",
            reason=reason,
            confidence=round(details["scores"].get(chosen_tier_name, 0.0), 4),
            features={**feats, "bandit_details": details},
        )

        # Store shadow recommendation in features for logging
        feats["shadow_bandit"] = {
            "tier": chosen_tier_name,
            "model": chosen_tier.model,
            "base_tier": ranker_tier,
            "reason": reason,
        }

        if self.shadow:
            # Shadow mode (release default): do NOT intercept execution.
            # Return None to let ranker or rules make the active decision.
            return None

        return decision

    def update(self, tier_name: str, feats: dict[str, Any], reward: float) -> None:
        """Update arm with observed reward."""
        if tier_name not in self.arms:
            return
        x = featurize(feats)
        self.arms[tier_name].update(x, reward)

    def save(self, path: str | Path) -> None:
        """Persist bandit parameters."""
        payload = {
            "version": 1,
            "algorithm": self.algorithm,
            "arms": {
                name: {"A": arm.A.tolist(), "b": arm.b.tolist(), "n_pulls": arm.n_pulls}
                for name, arm in self.arms.items()
            },
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, allow_nan=False))

    def load(self, path: str | Path) -> None:
        """Load persisted bandit parameters."""
        payload = json.loads(Path(path).read_text())
        if not isinstance(payload, dict) or payload.get("version") != 1 or payload.get("algorithm") != self.algorithm or not isinstance(payload.get("arms"), dict):
            raise ValueError("invalid or unsupported bandit state")
        for name in self.arms:
            data = payload["arms"].get(name)
            if not isinstance(data, dict):
                raise ValueError(f"missing bandit arm {name}")
            A = np.asarray(data.get("A"), dtype=np.float64)
            b = np.asarray(data.get("b"), dtype=np.float64)
            n = data.get("n_pulls")
            if A.shape != (D_FEATURES, D_FEATURES) or b.shape != (D_FEATURES,) or not np.isfinite(A).all() or not np.isfinite(b).all() or not isinstance(n, int) or n < 0:
                raise ValueError(f"invalid bandit state for arm {name}")
            self.arms[name].A, self.arms[name].b, self.arms[name].n_pulls = A, b, n
