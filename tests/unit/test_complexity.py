from router.config import RouterConfig, load_config
from router.core.types import CanonicalRequest, Context, Message
from router.features.step import step_features
from router.policy.complexity import ComplexityPolicy


def _three_tier_config(tmp_path) -> RouterConfig:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
tiers:
  local-tiny:
    provider: ollama
    model: qwen2.5-coder:1.5b
    base_url: "http://127.0.0.1:11434/v1"
  local-small:
    provider: ollama
    model: qwen3-vl:4b
    base_url: "http://127.0.0.1:11434/v1"
  local-large:
    provider: ollama
    model: qwen3:8b
    base_url: "http://127.0.0.1:11434/v1"
routing:
  default_tier: local-tiny
  tools_tier: local-large
  long_context_tier: local-large
  long_context_tokens: 6000
  escalation_tokens: 20000
aliases:
  auto: null
"""
    )
    return load_config(cfg_file)


def test_complexity_policy_routing(tmp_path):
    cfg = _three_tier_config(tmp_path)
    policy = ComplexityPolicy(cfg)

    # 1. Simple queries -> local-tiny (qwen2.5-coder:1.5b)
    simple_prompts = [
        "Hello there!",
        "What is 15 * 12?",
        "What is the capital of Australia?",
        "Define polymorphism in simple words",
    ]
    for p in simple_prompts:
        req = CanonicalRequest(
            requested_model="auto",
            messages=[Message(role="user", content=p)],
            tools=[],
            stream=False,
            max_tokens=None,
            session_id=None,
            api_format="openai",
        )
        ctx = Context(config=cfg)
        feats = step_features(req, ctx)
        dec = policy.decide(req, feats, ctx)
        assert dec is not None
        assert dec.tier == "local-tiny", f"Expected local-tiny for {p!r}, got {dec.tier}"
        assert dec.model == "qwen2.5-coder:1.5b"

    # 2. Medium tasks -> local-small (qwen3-vl:4b)
    medium_prompts = [
        "Write a python function to parse a JSON file safely",
        "Implement binary search on a sorted integer list",
        "Write a regular expression to validate a phone number",
        "Write a unit test with pytest for this calculator class",
    ]
    for p in medium_prompts:
        req = CanonicalRequest(
            requested_model="auto",
            messages=[Message(role="user", content=p)],
            tools=[],
            stream=False,
            max_tokens=None,
            session_id=None,
            api_format="openai",
        )
        ctx = Context(config=cfg)
        feats = step_features(req, ctx)
        dec = policy.decide(req, feats, ctx)
        assert dec is not None
        assert dec.tier == "local-small", f"Expected local-small for {p!r}, got {dec.tier}"
        assert dec.model == "qwen3-vl:4b"

    # 3. Complex tasks -> local-large (qwen3:8b)
    complex_prompts = [
        "Write a concurrent worker pool in Go with mutex and channels",
        "Implement a distributed consensus algorithm using Raft in Rust",
        "Debug this traceback: Traceback (most recent call last): File 'server.py', line 12",
        "Architect an event-driven microservices system for high scale",
    ]
    for p in complex_prompts:
        req = CanonicalRequest(
            requested_model="auto",
            messages=[Message(role="user", content=p)],
            tools=[],
            stream=False,
            max_tokens=None,
            session_id=None,
            api_format="openai",
        )
        ctx = Context(config=cfg)
        feats = step_features(req, ctx)
        dec = policy.decide(req, feats, ctx)
        assert dec is not None
        assert dec.tier == "local-large", f"Expected local-large for {p!r}, got {dec.tier}"
        assert dec.model == "qwen3:8b"

    # 4. Explicit model override honored
    req_pinned = CanonicalRequest(
        requested_model="qwen3:8b",
        messages=[Message(role="user", content="Hello")],
        tools=[],
        stream=False,
        max_tokens=None,
        session_id=None,
        api_format="openai",
    )
    dec_pinned = policy.decide(req_pinned, step_features(req_pinned, ctx), ctx)
    assert dec_pinned is None  # Honors explicit model pin
