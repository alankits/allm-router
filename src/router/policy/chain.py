"""Policy chain: the first non-None decision wins (PLAN section 5).

Phase 0 order: rules -> fallback. Phase 1 inserts sticky before rules; the
privacy floor slots in first in Phase 2; learned policies (ranker/bandit)
slot in before rules in Phases 3-4. Nothing in the chain changes format.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from router.core.types import CanonicalRequest, Context, Decision, Policy

if TYPE_CHECKING:
    from router.config import RouterConfig


class Chain:
    def __init__(self, policies: list[Policy]) -> None:
        self.policies = policies

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision:
        for policy in self.policies:
            decision = policy.decide(req, feats, ctx)
            if decision is not None:
                return decision
        raise RuntimeError("policy chain ended without a decision: add a FallbackPolicy at the end")


def build_policy_chain(config: RouterConfig) -> list[Policy]:
    """Build the standard policy chain based on configuration.

    Order: Privacy -> Multimodal -> Complexity guard -> Sticky -> Bandit (shadow)
    -> Ranker -> Complexity -> Rules -> Fallback.
    """
    from router.policy.bandit import BanditPolicy
    from router.policy.complexity import ComplexityPolicy
    from router.policy.fallback import FallbackPolicy
    from router.policy.guards import ComplexityGuardPolicy
    from router.policy.multimodal import MultimodalPolicy
    from router.policy.ranker import RankerPolicy
    from router.policy.rules import RulesPolicy
    from router.policy.sticky import StickyPolicy
    from router.privacy.floor import PrivacyPolicy

    policies: list[Policy] = [
        PrivacyPolicy(config),
        MultimodalPolicy(config),
        ComplexityGuardPolicy(config),
        StickyPolicy(config),
    ]

    ranker = RankerPolicy(config)
    if config.bandit.enabled:
        bandit = BanditPolicy(config, ranker=ranker)
        bandit.shadow = True
        policies.append(bandit)

    if config.ranker.enabled and ranker.usable:
        policies.append(ranker)

    policies.extend([ComplexityPolicy(config), RulesPolicy(config), FallbackPolicy(config)])
    return policies
