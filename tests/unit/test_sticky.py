"""Sticky session tests (Phase 1 acceptance): sessions keep their model unless escalation fires."""

import pytest

from router.config import LogConfig, RoutingConfig, RouterConfig, ServerConfig, TierConfig
from router.core.normalize import from_openai
from router.core.session import SessionStore
from router.core.types import Context
from router.features.text import text_features
from router.pipeline import Runtime
from router.policy.fallback import FallbackPolicy
from router.policy.rules import RulesPolicy
from router.policy.sticky import StickyPolicy
from router.store.sqlite import DecisionStore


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


def _runtime(config: RouterConfig) -> Runtime:
    store = DecisionStore(":memory:")
    return Runtime(
        config, store, [StickyPolicy(config), RulesPolicy(config), FallbackPolicy(config)],
        {"local-small": object(), "local-large": object()},
    )


def _decide(rt: Runtime, config: RouterConfig, user_text: str, session_id: str):
    req = from_openai({"model": "auto", "messages": [{"role": "user", "content": user_text}]})
    decision, _ = rt.decide(req, session_id)
    rt.remember_choice(session_id, decision)
    return decision


def test_short_session_stays_on_default(config: RouterConfig) -> None:
    rt = _runtime(config)
    decisions = [_decide(rt, config, f"step {i}", "s-sticky") for i in range(20)]
    models = {d.model for d in decisions}
    assert models == {"qwen2.5-coder:3b"}
    # the first decision comes from the fallback, the rest from stickiness
    assert {d.source for d in decisions[1:]} == {"sticky"}


def test_escalation_switches_exactly_once(config: RouterConfig) -> None:
    rt = _runtime(config)
    decisions = [_decide(rt, config, f"step {i}", "s-esc") for i in range(5)]
    assert {d.model for d in decisions} == {"qwen2.5-coder:3b"}
    # a huge context arrives: escalation past the sticky model
    decisions.append(_decide(rt, config, "context " * 12000, "s-esc"))
    assert {d.model for d in decisions} == {"qwen2.5-coder:3b", "qwen3:8b"}
    assert decisions[-1].source in {"rules", "fallback"}
    # afterwards the session keeps the escalated model (sticky again)
    more = [_decide(rt, config, f"step {i}", "s-esc") for i in range(5)]
    assert {d.model for d in more} == {"qwen3:8b"}
    assert {d.source for d in more} == {"sticky"}
    switched = sum(
        1 for a, b in zip(decisions, decisions[1:] + more[:1]) if a.model != b.model
    )
    assert switched == 1


def test_sticky_is_ignorant_of_strangers(config: RouterConfig) -> None:
    rt = _runtime(config)
    decision = _decide(rt, config, "hello", "never-seen")
    assert decision.source == "fallback"
    assert decision.model == "qwen2.5-coder:3b"


def test_long_context_still_escalates_without_session(config: RouterConfig) -> None:
    store = DecisionStore(":memory:")
    chain = [StickyPolicy(config), RulesPolicy(config), FallbackPolicy(config)]
    req = from_openai({"model": "auto", "messages": [{"role": "user", "content": "word " * 9000}]})
    feats = text_features(req)
    ctx = Context(current_sticky_model=None, config=config)
    sources = [d for d in (p.decide(req, feats, ctx) for p in chain) if d is not None]
    assert sources[0].source == "rules"
    assert sources[0].tier == "local-large"
