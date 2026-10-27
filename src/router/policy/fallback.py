"""Last-resort policy: the chain never returns None past this one.

Honours an explicitly requested configured model (an agent that pins a model
gets that model), otherwise the configured default tier.
"""

from __future__ import annotations

from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision


class FallbackPolicy:
    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision:
        requested = self.config.resolve_model_alias(req.requested_model)
        tier_name = self.config.routing.default_tier
        target_model: str | None = None
        for tier in self.config.tiers.values():
            if requested is not None and tier.model == requested:
                tier_name = tier.name
                target_model = tier.model
                break
        if requested is None:
            requested = self.config.default_tier.model
        if target_model is None:
            target_model = requested if requested in {t.model for t in self.config.tiers.values()} else self.config.default_tier.model
        if target_model != self.config.default_tier.model:
            reason = f"agent explicitly requested {target_model}; honouring it"
        else:
            reason = "no rule fired; using the default tier"
        tier = self.config.tier(tier_name)
        return Decision(model=tier.model, tier=tier.name, source="fallback", reason=reason, features=dict(feats))
