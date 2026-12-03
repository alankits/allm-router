"""Baselines for offline evaluation (PLAN section 10, step 4).

- AlwaysFrontier / AlwaysCheapest — lower and upper cost anchors.
- RandomBaseline — seeded uniform tier choices (cost-matchedness noted in its
  metrics row, never tuned after seeing results).
- RulesBaseline — the Phase 0 rule behaviour projected into benchmark tier
  space: tools or long context escalate to the big tier, everything else stays
  on the cheapest tier.
"""

from __future__ import annotations

import random
from typing import Any, Protocol

DEFAULT_LONG_CONTEXT_TOKENS = 6000


class Router(Protocol):
    def route(self, index: int, feats: dict[str, Any]) -> int: ...


class AlwaysFrontier:
    name = "always-frontier"

    def route(self, index: int, feats: dict[str, Any]) -> int:
        return 3


class AlwaysCheapest:
    name = "always-cheapest"

    def route(self, index: int, feats: dict[str, Any]) -> int:
        return 0


class RandomBaseline:
    name = "random"

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def route(self, index: int, feats: dict[str, Any]) -> int:
        return self.rng.randint(0, 3)


class RulesBaseline:
    """The Phase 0 rules, in benchmark tier space (they cost nothing to run)."""

    name = "phase0-rules"

    def __init__(
        self,
        tools_tier: int = 3,
        long_context_tier: int = 3,
        long_context_tokens: int = DEFAULT_LONG_CONTEXT_TOKENS,
    ) -> None:
        self.tools_tier = tools_tier
        self.long_context_tier = long_context_tier
        self.long_context_tokens = long_context_tokens

    def route(self, index: int, feats: dict[str, Any]) -> int:
        if feats.get("has_tools"):
            return self.tools_tier
        if float(feats.get("context_tokens", 0) or 0) > self.long_context_tokens:
            return self.long_context_tier
        return 0


def all_baselines(seed: int = 7) -> list[Router]:
    return [AlwaysFrontier(), AlwaysCheapest(), RandomBaseline(seed), RulesBaseline()]
