"""Policy chain: the first non-None decision wins (PLAN section 5).

Phase 0 order: rules -> fallback. Phase 1 inserts sticky before rules; the
privacy floor slots in first in Phase 2; learned policies (ranker/bandit)
slot in before rules in Phases 3-4. Nothing in the chain changes format.
"""

from __future__ import annotations

from typing import Any

from router.core.types import CanonicalRequest, Context, Decision, Policy


class Chain:
    def __init__(self, policies: list[Policy]) -> None:
        self.policies = policies

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision:
        for policy in self.policies:
            decision = policy.decide(req, feats, ctx)
            if decision is not None:
                return decision
        raise RuntimeError("policy chain ended without a decision: add a FallbackPolicy at the end")
