"""Runtime assembly shared by both API formats.

Holds the config, the policy chain, one adapter per tier, the decision store
and the session memory. The API layer stays thin; routing logic lives nowhere else.
"""

from __future__ import annotations

import json
import os
from typing import Any

from router.adapters import OpenAICompatAdapter
from router.adapters.base import Adapter, AdapterError
from router.config import RouterConfig
from router.core.session import SessionStore
from router.core.types import AdapterResponse, CanonicalRequest, Chunk, Context, Decision, Policy
from router.features.step import step_features
from router.outcomes.reward import step_reward
from router.outcomes.signals import outcome_signals
from router.policy.bandit import BanditPolicy
from router.privacy.floor import PrivacyFloor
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
        self.privacy_floor = PrivacyFloor(config)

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
        self,
        req: CanonicalRequest,
        session_id: str | None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Decision, dict[str, Any]]:
        step_idx = self.sessions.step_index(session_id)
        reqs_since_switch = self.sessions.requests_since_switch(session_id)
        is_priv = self.sessions.is_private(session_id)

        ctx = Context(
            current_sticky_model=self.sessions.current(session_id),
            config=self.config,
            session_id=session_id,
            is_private_session=is_priv,
            step_index=step_idx,
            requests_since_switch=reqs_since_switch,
        )

        feats = step_features(req, ctx)

        # Privacy floor check (incremental)
        scanned = self.sessions.scanned_hashes(session_id)
        priv_res, new_hashes = self.privacy_floor.check(
            req, ctx, headers=headers, scanned_hashes=scanned
        )
        self.sessions.add_scanned_hashes(session_id, new_hashes)

        if priv_res.hit:
            feats["privacy_hit"] = True
            feats["privacy_reasons"] = priv_res.reasons
            self.sessions.mark_private(session_id)
            ctx.is_private_session = True
        else:
            feats["privacy_hit"] = False
            feats["privacy_reasons"] = []

        # Process outcome signals from this step for the preceding step in this session (Phase 4)
        if session_id and step_idx > 0:
            self._process_previous_step_outcomes(session_id, feats, req)

        for policy in self.policies:
            decision = policy.decide(req, feats, ctx)
            if decision is not None:
                return decision, feats
        raise RuntimeError("policy chain ended without a decision: add a FallbackPolicy at the end")

    def _process_previous_step_outcomes(
        self, session_id: str, current_feats: dict[str, Any], current_req: CanonicalRequest
    ) -> None:
        try:
            prev_decision = self.store.last_decision_for_session(session_id)
            if not prev_decision:
                return
            signals = outcome_signals(current_feats, current_req)
            for sig, val in signals.items():
                if val:
                    self.store.record_outcome(prev_decision["id"], sig, 1.0)

            bandit = next((p for p in self.policies if isinstance(p, BanditPolicy)), None)
            if bandit and prev_decision["tier"]:
                prev_cost = float(prev_decision["estimated_cost"] or 0.0)
                reward, _ = step_reward(signals, prev_cost, lam=self.config.bandit.lambda_cost)
                prev_feats = json.loads(prev_decision["features_json"]) if prev_decision["features_json"] else {}
                bandit.update(prev_decision["tier"], prev_feats, reward)
        except Exception:
            # Outcome processing is best-effort and must not interrupt routing
            pass

    def remember_choice(self, session_id: str | None, decision: Decision) -> None:
        self.sessions.remember(session_id, decision.model)
        self.sessions.advance_step(session_id)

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
