"""Sticky policy (Phase 1): protect prompt caches by keeping one model per session.

A session keeps its current model unless the context escalates past the config
threshold — then we return None and let the rules (or later, learned policies)
pick a new tier. After that the session is sticky on the new model.
"""

from __future__ import annotations

from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision


class StickyPolicy:
    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        model = ctx.current_sticky_model
        if not model:
            return None
        tier = next((t for t in self.config.tiers.values() if t.model == model), None)
        if tier is None:
            return None  # model vanished from config; let the rest of the chain route
        escalation = feats.get("context_tokens", 0) > self.config.routing.escalation_tokens
        if escalation:
            return None  # let the rules propose a bigger tier
        return Decision(
            model=tier.model,
            tier=tier.name,
            source="sticky",
            reason=f"session already on {tier.model}; keeping it for prompt-cache locality",
            features=dict(feats),
        )
