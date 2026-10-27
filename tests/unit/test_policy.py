"""Policy tests: rules fire with the expected tier and a non-empty reason (Phase 0 gate)."""

import pytest

from router.config import (
    LogConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.core.normalize import from_openai
from router.core.types import Context
from router.features.text import text_features
from router.policy.chain import Chain
from router.policy.fallback import FallbackPolicy
from router.policy.rules import RulesPolicy


@pytest.fixture
def config() -> RouterConfig:
    return RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers={
            "local-small": TierConfig("local-small", "ollama", "qwen2.5-coder:3b", "http://127.0.0.1:11434/v1"),
            "local-large": TierConfig("local-large", "ollama", "qwen3:8b", "http://127.0.0.1:11434/v1"),
        },
        routing=RoutingConfig(
            default_tier="local-small",
            tools_tier="local-large",
            long_context_tier="local-large",
            long_context_tokens=6000,
            escalation_tokens=20000,
        ),
        aliases={"auto": None},
    )


def _req(body: dict) -> object:
    return from_openai(body)


def test_short_prompt_uses_default_tier(config: RouterConfig) -> None:
    req = _req({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    decision = RulesPolicy(config).decide(req, text_features(req), Context(config=config))
    assert decision is None  # the chain's fallback handles the default


def test_fallback_resolves_auto_to_default_tier(config: RouterConfig) -> None:
    req = _req({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    decision = FallbackPolicy(config).decide(req, text_features(req), Context())
    assert decision.model == "qwen2.5-coder:3b"
    assert decision.tier == "local-small"
    assert decision.source == "fallback"
    assert decision.reason.strip()


def test_tool_calls_go_to_the_bigger_tier(config: RouterConfig) -> None:
    req = _req({"model": "auto", "messages": [{"role": "user", "content": "list files"}],
                "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}]})
    decision = RulesPolicy(config).decide(req, text_features(req), Context(config=config))
    assert decision is not None
    assert decision.tier == "local-large"
    assert "tool" in decision.reason.lower()


def test_long_context_goes_to_the_bigger_tier(config: RouterConfig) -> None:
    long_body = "word " * 6000
    req = _req({"model": "auto", "messages": [{"role": "user", "content": long_body}]})
    feats = text_features(req)
    assert feats["context_tokens"] > 6000
    decision = RulesPolicy(config).decide(req, feats, Context(config=config))
    assert decision is not None
    assert decision.tier == "local-large"
    assert decision.reason.strip()


def test_explicitly_requested_configured_model_is_honoured(config: RouterConfig) -> None:
    req = _req({"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    decision = FallbackPolicy(config).decide(req, text_features(req), Context())
    assert decision.model == "qwen3:8b"
    assert "requested" in decision.reason.lower()


def test_chain_first_non_none_wins(config: RouterConfig) -> None:
    req = _req({"model": "auto", "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}]})
    chain = Chain([RulesPolicy(config), FallbackPolicy(config)])
    decision = chain.decide(req, text_features(req), Context())
    assert decision is not None and decision.source == "rules"
    assert decision.tier == "local-large"


def test_chain_falls_through_to_default(config: RouterConfig) -> None:
    req = _req({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    chain = Chain([RulesPolicy(config), FallbackPolicy(config)])
    decision = chain.decide(req, text_features(req), Context(config=config))
    assert decision is not None
    assert decision.tier == "local-small"
    assert decision.source == "fallback"
    assert decision.features  # snapshot recorded for replay
