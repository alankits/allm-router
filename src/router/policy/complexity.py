"""Semantic complexity decision policy (Phase 6, sub-millisecond classifier).

Evaluates user prompt complexity using deterministic semantic analysis and
feature indicators in < 0.1 ms (no GPU memory, no heavy PyTorch models):
  - SIMPLE  -> local-tiny  (qwen2.5-coder:1.5b) : Greetings, arithmetic, trivia, short definitions
  - MEDIUM  -> local-small (qwen3-vl:4b)        : Single functions, standard algorithms, regex, refactoring
  - COMPLEX -> local-large (qwen3:8b)           : Concurrency, async, distributed systems, architecture,
                                                 stack trace debugging, tools, multi-file code
"""

from __future__ import annotations

import re
from typing import Any

from router.config import RouterConfig
from router.core.types import CanonicalRequest, Context, Decision

# Complex indicators: concurrency, distributed systems, architecture, deep debugging, security
_COMPLEX_PATTERNS = re.compile(
    r"(?i)\b(?:"
    r"concurrent|multithread(?:ed|ing)?|thread[\s_-]?pool|worker[\s_-]?pool|"
    r"mutex|semaphore|deadlock|race[\s_-]?condition|atomic|"
    r"asyncio|tokio|distributed|raft|paxos|consensus|byzantine|"
    r"microservice|event[\s_-]?driven|(?:software|system|service|distributed)\s+architecture|scalab(?:le|ility)|"
    r"traceback|assertionerror|segmentation[\s_-]?fault|core[\s_-]?dump|"
    r"memory[\s_-]?leak|profiling|optimization|cryptograph(?:y|ic)|"
    r"reverse[\s_-]?engineer|kernel|driver|assembly|compiler"
    r")\b"
)

# Medium indicators: programming functions, algorithms, data structures, regex, web scripting
_MEDIUM_PATTERNS = re.compile(
    r"(?i)\b(?:"
    r"implement|function|algorithm|class|method|struct|interface|"
    r"regex|regular[\s_-]?expression|parse|parser|json|yaml|sql|query|"
    r"binary[\s_-]?tree|linked[\s_-]?list|hash[\s_-]?map|graph|sort|sorting|"
    r"unit[\s_-]?test|pytest|refactor|script|scrape|api[\s_-]?endpoint"
    r")\b"
)

# Simple indicators: greetings, basic arithmetic, short definitions, trivia
_SIMPLE_PATTERNS = re.compile(
    r"(?i)\b(?:"
    r"hi|hello|hey|good[\s_-]?(?:morning|afternoon|evening)|howdy|"
    r"what[\s_-]?is|who[\s_-]?is|when[\s_-]?did|where[\s_-]?is|capital[\s_-]?of|"
    r"meaning[\s_-]?of|define|synonym|antonym|translate|convert"
    r")\b"
)


class ComplexityPolicy:
    """Sub-millisecond semantic complexity classifier."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self.tiny_tier = "local-tiny" if "local-tiny" in config.tiers else list(config.tiers.keys())[0]
        self.small_tier = "local-small" if "local-small" in config.tiers else self.tiny_tier
        self.large_tier = "local-large" if "local-large" in config.tiers else list(config.tiers.keys())[-1]

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        # Respect explicit concrete model requests (not 'auto')
        if req.requested_model not in self.config.aliases and req.requested_model != "auto":
            for tier in self.config.tiers.values():
                if req.requested_model in {tier.model, tier.name}:
                    return None

        # 1. Tools in request -> immediately local-large for structured execution
        if feats.get("has_tools") or feats.get("n_tools", 0) > 0:
            tier = self.config.tier(self.large_tier)
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="complexity-policy",
                reason=f"complex request with {feats.get('n_tools', 0)} tool definitions -> routing to large model",
                features=feats,
            )

        # 2. Test failure markers or recent tool errors -> local-large for debugging
        if feats.get("test_failure_markers") or feats.get("tool_errors_last_3", 0) > 0:
            tier = self.config.tier(self.large_tier)
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="complexity-policy",
                reason="test failure or tool error detected in session -> routing to large model for debugging",
                features=feats,
            )

        # Extract latest user message text
        prompt_text = ""
        for m in reversed(req.messages):
            if m.role == "user":
                content = m.content
                if isinstance(content, str):
                    prompt_text = content
                elif isinstance(content, list):
                    prompt_text = " ".join(getattr(b, "text", "") or "" for b in content)
                if prompt_text:
                    break

        prompt_clean = prompt_text.strip()
        tokens_est = feats.get("context_tokens", len(prompt_clean) // 4)

        # 3. Context size checks
        if tokens_est > self.config.routing.long_context_tokens:
            tier = self.config.tier(self.large_tier)
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="complexity-policy",
                reason=f"long context (~{tokens_est} tokens) -> routing to large model",
                features=feats,
            )

        # 4. Semantic pattern matching
        has_complex = bool(_COMPLEX_PATTERNS.search(prompt_clean))
        has_medium = bool(_MEDIUM_PATTERNS.search(prompt_clean))
        code_ratio = feats.get("code_ratio", 0.0)

        # High complexity
        if has_complex or (tokens_est > 600 and code_ratio > 0.3):
            tier = self.config.tier(self.large_tier)
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="complexity-policy",
                reason="complex technical/architectural task detected -> routing to large model",
                features=feats,
            )

        # Medium complexity
        if has_medium or code_ratio > 0.15 or tokens_est > 120:
            tier = self.config.tier(self.small_tier)
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="complexity-policy",
                reason="moderate programming or structured task detected -> routing to medium model",
                features=feats,
            )

        # Simple request (greetings, short questions, trivia, basic math)
        tier = self.config.tier(self.tiny_tier)
        return Decision(
            model=tier.model,
            tier=tier.name,
            source="complexity-policy",
            reason="simple query/task detected -> routing to smallest efficient model",
            features=feats,
        )
