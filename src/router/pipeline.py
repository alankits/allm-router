"""Runtime assembly shared by both API formats.

Holds the config, the policy chain, one adapter per tier, the decision store
and the session memory. The API layer stays thin; routing logic lives nowhere else.
"""

from __future__ import annotations

import os
from typing import Any

from router.adapters import OpenAICompatAdapter
from router.adapters.base import Adapter, AdapterError
from router.config import RouterConfig
from router.core.session import SessionStore
from router.core.types import AdapterResponse, CanonicalRequest, Chunk, Context, Decision, Policy
from router.features.text import text_features
from router.store.sqlite import DecisionStore


class Runtime:
    def __init__(
        self,
        config: RouterConfig,
        store: DecisionStore,
        chain: list[Policy],
        adapters: dict[str, Adapter],
        sessions: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.policies = list(chain)
        self.adapters = adapters
        self.sessions = sessions or SessionStore()

    @classmethod
    def from_config(cls, config: RouterConfig, store: DecisionStore, chain: list[Policy]) -> Runtime:
        adapters: dict[str, Adapter] = {}
        for name, tier in config.tiers.items():
            key = os.environ.get(tier.api_key_env) if tier.api_key_env else None
            adapters[name] = OpenAICompatAdapter(tier.base_url, api_key=key)
        return cls(config, store, chain, adapters)

    def adapter_for(self, decision: Decision) -> Adapter:
        return self.adapters[decision.tier]

    def decide(
        self, req: CanonicalRequest, session_id: str | None
    ) -> tuple[Decision, dict[str, Any]]:
        feats = text_features(req)
        ctx = Context(current_sticky_model=self.sessions.current(session_id), config=self.config)
        for policy in self.policies:
            decision = policy.decide(req, feats, ctx)
            if decision is not None:
                return decision, feats
        raise RuntimeError("policy chain ended without a decision: add a FallbackPolicy at the end")

    def remember_choice(self, session_id: str | None, decision: Decision) -> None:
        self.sessions.remember(session_id, decision.model)

    async def aclose(self) -> None:
        for adapter in self.adapters.values():
            close = getattr(adapter, "aclose", None)
            if close:
                await close()
        self.store.close()


def decision_card(decision: Decision) -> str:
    """Compact JSON for the x-router-decision header (decision cards, Phase 2)."""
    import json

    return json.dumps(
        {"model": decision.model, "tier": decision.tier, "source": decision.source, "reason": decision.reason}
    )


def usage_from_response(resp: AdapterResponse) -> dict[str, int] | None:
    usage = resp.usage
    if not isinstance(usage, dict):
        return None
    return {
        "prompt": int(usage.get("prompt_tokens") or 0),
        "completion": int(usage.get("completion_tokens") or 0),
    }


def usage_from_chunk(data: dict[str, Any] | None) -> dict[str, int] | None:
    if data and data.get("usage"):
        return usage_from_response(
            AdapterResponse(status_code=200, data=data, usage=data["usage"])
        )
    return None


def openai_error_body(message: str, err_type: str = "api_error", code: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"message": message, "type": err_type}
    if code:
        error["code"] = code
    return {"error": error}


__all__ = ["Runtime", "decision_card", "openai_error_body", "usage_from_chunk", "usage_from_response", "AdapterError", "Chunk"]
