"""Laya Semantic Complexity Decision Policy (Phase 6 policy plugin).

Uses `convaiinnovations/laya-typed-decisions` to semantically classify
user prompts into complexity levels and route to the most efficient tier:
  SIMPLE  -> Tier 0 (local-tiny: qwen2.5-coder:1.5b)
  MEDIUM  -> Tier 1 (local-small: qwen3-vl:4b)
  COMPLEX -> Tier 2 (local-large: qwen3:8b)
"""

from __future__ import annotations

import os
from typing import Any

from router.config import RouterConfig, TierConfig
from router.core.types import CanonicalRequest, Context, Decision

QUESTIONS = {
    "complexity": {
        "type": "choice",
        "instructions": (
            "Classify the reasoning and implementation complexity required to answer the user request."
        ),
        "criteria": {
            "SIMPLE": (
                "A straightforward factual question, simple syntax question, trivia, or basic calculation."
            ),
            "MEDIUM": (
                "A self-contained programming task, standard function implementation, or single-file utility."
            ),
            "COMPLEX": (
                "A difficult algorithmic task, distributed system, complex concurrency, architectural design, multi-file code, or multi-step debugging."
            ),
        },
    }
}


class LayaPolicy:
    """Natural-language semantic prompt complexity router using Laya."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self.enabled = bool(getattr(config, "laya", None) and config.laya.enabled)
        self.device = getattr(config.laya, "device", "cuda") if self.enabled else "cpu"
        self.agent: Any = None
        self.load_error: str | None = None
        if self.enabled:
            self._load()

    def _load(self) -> None:
        try:
            import laya
            model_name = getattr(self.config.laya, "model_name", "convaiinnovations/laya-typed-decisions")
            # Set memory allocation configuration to avoid CUDA fragmentation
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            try:
                self.agent = laya.load(model_name, device=self.device)
            except Exception:
                # If GPU memory is occupied (e.g. by running Ollama), fallback smoothly to CPU
                self.agent = laya.load(model_name, device="cpu")
        except Exception as exc:
            self.load_error = str(exc)
            self.agent = None

    @property
    def usable(self) -> bool:
        return self.agent is not None

    def decide(self, req: CanonicalRequest, feats: dict[str, Any], ctx: Context) -> Decision | None:
        if not self.enabled or not self.usable:
            return None

        # Honour explicit concrete model requests (not 'auto')
        if req.requested_model not in self.config.aliases and req.requested_model != "auto":
            for tier in self.config.tiers.values():
                if req.requested_model in {tier.model, tier.name}:
                    return None

        # Extract latest user message
        prompt_text = ""
        for m in reversed(req.messages):
            if m.role == "user":
                content = m.content
                if isinstance(content, str):
                    prompt_text = content
                elif isinstance(content, list):
                    for b in content:
                        text = getattr(b, "text", None)
                        if text:
                            prompt_text = text
                            break
                if prompt_text:
                    break

        if not prompt_text.strip():
            return None

        try:
            result = self.agent.predict({"body": prompt_text.strip()}, QUESTIONS)
            answer = result["answers"]["complexity"]
            choice = answer.get("choice", "SIMPLE")
            probs = answer.get("probabilities", {})
            confidence = float(probs.get(choice, 0.5))

            # Tier mapping from config
            mapping = getattr(self.config.laya, "mapping", {})
            tier_name = mapping.get(choice)
            if not tier_name or tier_name not in self.config.tiers:
                tier_order = list(self.config.tiers.keys())
                if choice == "SIMPLE":
                    tier_name = tier_order[0]
                elif choice == "MEDIUM":
                    tier_name = tier_order[1] if len(tier_order) > 1 else tier_order[0]
                else:
                    tier_name = tier_order[-1]

            tier: TierConfig = self.config.tiers[tier_name]
            reason = (
                f"laya semantic classifier: task complexity is {choice} "
                f"({confidence:.0%} confidence); routed to {tier_name}"
            )
            return Decision(
                model=tier.model,
                tier=tier.name,
                source="laya",
                reason=reason,
                confidence=round(confidence, 4),
                features={**feats, "laya_complexity": choice, "laya_probabilities": probs},
            )
        except Exception:
            # Laya is a helper policy; if inference fails, pass through to the rest of the chain
            return None
