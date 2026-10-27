"""The Phase 0 rule router: one simple, explainable rule set.

Rules read the feature snapshot only — no network calls, so decisions replay
offline (PLAN section 3). Missing a rule returns None and lets the next policy
(or the chain's fallback) speak.
"""

from __future__ import annotations

from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision


def _decision(config: RouterConfig, tier_name: str, source: str, reason: str, feats: dict[str, Any]) -> Decision:
    tier = config.tier(tier_name)
    return Decision(model=tier.model, tier=tier.name, source=source, reason=reason, features=dict(feats))


class RulesPolicy:
    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        routing = self.config.routing
        if routing.tools_tier and feats.get("has_tools") and routing.tools_tier in self.config.tiers:
            return _decision(
                self.config,
                routing.tools_tier,
                "rules",
                f"{feats.get('n_tools', 0)} tool definitions in the prompt; "
                "routing to the larger tier for reliable tool formatting",
                feats,
            )
        context_tokens = feats.get("context_tokens", 0)
        if (
            routing.long_context_tier
            and context_tokens > routing.long_context_tokens
            and routing.long_context_tier in self.config.tiers
        ):
            return _decision(
                self.config,
                routing.long_context_tier,
                "rules",
                f"prompt is long (~{context_tokens} tokens estimated); "
                "routing to the larger tier to keep context loss low",
                feats,
            )
        return None
