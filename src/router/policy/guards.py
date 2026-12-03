"""High-confidence capability guardrails that run before the learned ranker."""

from __future__ import annotations

import re
from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision

_LARGE_PATTERNS = re.compile(
    r"(?:"
    r"\bmulti[\s-]?file\b|"
    r"\b(?:three|four|five|several|multiple)\s+files?\b|"
    r"\bworker[\s-]?pool\b|\bbounded\s+queue\b|\bbackpressure\b|"
    r"\bgraceful\s+shutdown\b|\bcancell?ation\s+propagat\w*|"
    r"\bdistributed\s+(?:system|systems|service|services|consensus|transaction|transactions)\b|"
    r"\b(?:raft|paxos|consensus|network\s+partition|byzantine)\b|"
    r"\b(?:microservices?|event[\s-]?driven|outbox|idempotent\s+consumers?|compensating\s+transactions?)\b|"
    r"\bmemory[\s-]?leak\b|\bheap\s+dumps?\b|\brace\s+conditions?\b|\bdeadlock\b|"
    r"\bmemory[\s-]?model\b|\bhappens[\s-]?before\b|"
    r"\basync\s+actor\b|\btokio\b|"
    r"\b(?:formalize|formally)\b|\blean\s*4\b|\btheorems?\b|\bdiagonalization\b|\buncountable\b|"
    r"\bkkt\b|\bdual\s+problem\b|\bcomplementary\s+slackness\b|"
    r"\bexistence\s+and\s+uniqueness\b|\bconstrained\s+optimization\b|"
    r"\bexact\s+determinant\b|\bsymbolic\s+(?:math|expression|determinant)\b|"
    r"\b(?:prove|proof)\b|"
    r"\bconcurrent\s+load\b|\bunder\s+concurrent\b|"
    r"\btraceback\b|\bassertionerror\b|\bsegmentation[\s-]?fault\b|\bcore\s+dump\b|"
    r"\bmulti[\s-]?constraint\b|\bmulti[\s-]?tenant\b"
    r")",
    re.IGNORECASE,
)

_SIMPLE_CUES = re.compile(
    r"(?:"
    r"\bin\s+one\s+sentence\b|\bone\s+sentence\b|\bone[\s-]?line\b|"
    r"\bone\s+word\b|\bone\s+number\b|\banswer\s+with\b|"
    r"\bto\s+a\s+child\b|\bfor\s+a\s+child\b|\bmetaphor\b|"
    r"\bno\s+programming\s+needed\b|\bin\s+simple\s+terms\b|\bplain\s+english\b|"
    r"\bstatus\s*:|\btrivia\b"
    r")",
    re.IGNORECASE,
)

_ARITHMETIC_RE = re.compile(
    r"\bwhat\s+is\s+\d+(?:\.\d+)?\s*(?:[+\-*/x×]|plus|minus|times|divided\s+by)\s*"
    r"\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)

_SIMPLE_FIX_RE = re.compile(
    r"\bfix\b.{0,80}\b(?:function|bug|loop|code)\b|"
    r"\b(?:off[\s-]?by[\s-]?one|one[\s-]?line)\b.{0,40}\b(?:bug|fix|function)\b",
    re.IGNORECASE,
)

_MEDIUM_PATTERNS = re.compile(
    r"(?:"
    r"\b(?:write|implement|create|build|add)\b.{0,80}"
    r"\b(?:function|method|class|script|handler|regex|regular\s+expression|unit\s+test|endpoint)\b|"
    r"\bregex\b|\bregular\s+expression\b|\bdebounce\b|\bthread\s+pool\b|"
    r"\bexplain\s+why\b|\bunit\s+test\b|\bpytest\b|\brefactor\b|"
    r"\bparser?\b|\bapi\s+endpoint\b|\bsql\b|\bjson\b"
    r")",
    re.IGNORECASE,
)


def _latest_user_text(req: CanonicalRequest) -> str:
    for message in reversed(req.messages):
        if message.role != "user":
            continue
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(getattr(block, "text", "") or "" for block in content)
    return ""


class ComplexityGuardPolicy:
    """Deterministic guardrails for clear capability mismatches.

    These decisions are deliberately conservative: they only fire on strong
    signals, leaving ambiguous requests to the remaining policy chain.
    """

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self.tiny_tier = "local-tiny" if "local-tiny" in config.tiers else next(iter(config.tiers))
        self.small_tier = "local-small" if "local-small" in config.tiers else self.tiny_tier
        self.large_tier = (
            config.routing.long_context_tier
            if config.routing.long_context_tier in config.tiers
            else next(reversed(config.tiers))
        )
        self.tools_tier = (
            config.routing.tools_tier
            if config.routing.tools_tier in config.tiers
            else self.large_tier
        )

    def _decision(self, tier_name: str, source_reason: str, feats: dict[str, Any]) -> Decision:
        tier = self.config.tier(tier_name)
        return Decision(
            model=tier.model,
            tier=tier.name,
            source="complexity-guard",
            reason=source_reason,
            features=dict(feats),
        )

    def _is_pinned(self, req: CanonicalRequest) -> bool:
        requested = req.requested_model
        if requested in self.config.aliases or requested == "auto":
            return False
        return any(requested in {tier.model, tier.name} for tier in self.config.tiers.values())

    def decide(
        self,
        req: CanonicalRequest,
        feats: dict[str, Any],
        ctx: Context,
    ) -> Decision | None:
        if self._is_pinned(req):
            return None

        prompt = _latest_user_text(req).strip()
        tokens_est = int(feats.get("context_tokens", len(prompt) // 4) or 0)

        if _LARGE_PATTERNS.search(prompt):
            return self._decision(
                self.large_tier,
                "high-confidence systems/formal reasoning signals -> routing to large model",
                feats,
            )

        if _ARITHMETIC_RE.search(prompt):
            return self._decision(
                self.tiny_tier,
                "simple arithmetic request -> routing to smallest efficient model",
                feats,
            )

        if _SIMPLE_CUES.search(prompt):
            return self._decision(
                self.tiny_tier,
                "explicit simplicity cue -> routing to smallest efficient model",
                feats,
            )

        if len(prompt) <= 240 and _SIMPLE_FIX_RE.search(prompt):
            return self._decision(
                self.tiny_tier,
                "small single-function fix -> routing to smallest efficient model",
                feats,
            )

        if feats.get("has_tools") or feats.get("n_tools", 0) > 0:
            return self._decision(
                self.tools_tier,
                f"tool definitions present ({feats.get('n_tools', 0)}) -> routing to tools-capable tier",
                feats,
            )

        if feats.get("test_failure_markers") or feats.get("tool_errors_last_3", 0) > 0:
            return self._decision(
                self.large_tier,
                "test failure or recent tool error -> routing to large model for debugging",
                feats,
            )

        if tokens_est > self.config.routing.long_context_tokens:
            return self._decision(
                self.large_tier,
                f"long context (~{tokens_est} tokens) -> routing to large model",
                feats,
            )

        if _MEDIUM_PATTERNS.search(prompt):
            return self._decision(
                self.small_tier,
                "moderate single-file programming task -> routing to medium model",
                feats,
            )

        return None
