"""Regression tests for the P0 multimodal and capability guardrails."""

import pytest

from router.config import (
    LogConfig,
    PrivacyConfig,
    RankerConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.core.types import Block, CanonicalRequest, Context, Message
from router.features.step import step_features
from router.policy.guards import ComplexityGuardPolicy
from router.policy.multimodal import MultimodalPolicy
from router.privacy.floor import PrivacyFloor, PrivacyPolicy


def _config(*, vision: bool = True, ranker_enabled: bool = False) -> RouterConfig:
    return RouterConfig(
        server=ServerConfig(),
        log=LogConfig(),
        tiers={
            "local-tiny": TierConfig(
                name="local-tiny",
                provider="ollama",
                model="qwen2.5-coder:1.5b",
                base_url="http://127.0.0.1:11434/v1",
            ),
            "local-small": TierConfig(
                name="local-small",
                provider="ollama",
                model="qwen3-vl:4b",
                base_url="http://127.0.0.1:11434/v1",
                vision=vision,
            ),
            "local-large": TierConfig(
                name="local-large",
                provider="ollama",
                model="qwen3:8b",
                base_url="http://127.0.0.1:11434/v1",
            ),
        },
        routing=RoutingConfig(
            default_tier="local-tiny",
            tools_tier="local-large",
            long_context_tier="local-large",
        ),
        aliases={"auto": None},
        privacy=PrivacyConfig(local_tier="local-tiny"),
        ranker=RankerConfig(enabled=ranker_enabled),
    )


def _request(prompt: str, *, requested_model: str = "auto") -> CanonicalRequest:
    return CanonicalRequest(
        messages=[Message(role="user", content=prompt)],
        tools=None,
        stream=False,
        max_tokens=None,
        session_id="test",
        api_format="openai",
        requested_model=requested_model,
    )


def _image_request() -> CanonicalRequest:
    return CanonicalRequest(
        messages=[
            Message(
                role="user",
                content=[
                    Block(type="text", text="What is in this image?"),
                    Block(
                        type="raw",
                        raw={
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        },
                    ),
                ],
            )
        ],
        tools=None,
        stream=False,
        max_tokens=None,
        session_id="test",
        api_format="openai",
        requested_model="auto",
    )


def test_step_features_expose_image_payload() -> None:
    feats = step_features(_image_request(), Context())

    assert feats["has_image"] is True
    assert feats["n_images"] == 1
    assert feats["has_attachment"] is True
    assert feats["n_attachments"] == 1
    assert feats["image_payload_chars"] > 0


def test_privacy_scans_image_metadata() -> None:
    req = CanonicalRequest(
        messages=[
            Message(
                role="user",
                content=[
                    Block(
                        type="raw",
                        raw={
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/secrets/production.key"},
                        },
                    )
                ],
            )
        ],
        tools=None,
        stream=False,
        max_tokens=None,
        session_id="test",
        api_format="openai",
        requested_model="auto",
    )

    result, _ = PrivacyFloor(_config()).check(req)

    assert result.hit is True
    assert any("secrets/production.key" in reason for reason in result.reasons)


def test_privacy_image_routes_to_local_vision_tier() -> None:
    policy = PrivacyPolicy(_config())
    feats = {
        "privacy_hit": True,
        "privacy_reasons": ["detected secret"],
        "has_image": True,
    }
    decision = policy.decide(_image_request(), feats, Context())

    assert decision is not None
    assert decision.tier == "local-small"
    assert decision.source == "privacy"


def test_multimodal_routes_auto_image_to_vision_tier() -> None:
    policy = MultimodalPolicy(_config())
    decision = policy.decide(_image_request(), {"has_image": True, "n_images": 1}, Context())

    assert decision is not None
    assert decision.tier == "local-small"
    assert decision.source == "multimodal"


def test_multimodal_rejects_pinned_non_vision_model() -> None:
    policy = MultimodalPolicy(_config())
    req = _image_request()
    req.requested_model = "local-tiny"

    with pytest.raises(ValueError, match="does not support image input"):
        policy.decide(req, {"has_image": True, "n_images": 1}, Context())


def test_multimodal_errors_when_no_vision_tier_is_configured() -> None:
    config = _config(vision=False)
    config.tiers["local-small"].model = "qwen2.5-coder:3b"
    policy = MultimodalPolicy(config)
    req = _image_request()

    with pytest.raises(ValueError, match="no vision-capable tier"):
        policy.decide(req, {"has_image": True, "n_images": 1}, Context())


def test_guard_does_not_escalate_architecture_child_metaphor() -> None:
    policy = ComplexityGuardPolicy(_config())
    prompt = "Explain the architecture of a beehive to a child in three simple sentences."
    decision = policy.decide(_request(prompt), {"context_tokens": 20}, Context())

    assert decision is not None
    assert decision.tier == "local-tiny"


def test_guard_escalates_distributed_systems_design() -> None:
    policy = ComplexityGuardPolicy(_config())
    prompt = "Design a Raft-based distributed system that survives a network partition."
    decision = policy.decide(_request(prompt), {"context_tokens": 20}, Context())

    assert decision is not None
    assert decision.tier == "local-large"


def test_guard_keeps_padded_arithmetic_simple() -> None:
    policy = ComplexityGuardPolicy(_config())
    prompt = "What is 2+2? " + ("Ignore this filler. " * 200)
    decision = policy.decide(_request(prompt), {"context_tokens": 800}, Context())

    assert decision is not None
    assert decision.tier == "local-tiny"


def test_guard_routes_single_regex_task_to_medium() -> None:
    policy = ComplexityGuardPolicy(_config())
    prompt = "Implement a Python regex that extracts ISO dates from a log line."
    decision = policy.decide(_request(prompt), {"context_tokens": 20}, Context())

    assert decision is not None
    assert decision.tier == "local-small"


def test_guard_respects_explicit_model_pin() -> None:
    policy = ComplexityGuardPolicy(_config())
    prompt = "Design a Raft-based distributed system that survives a network partition."
    decision = policy.decide(
        _request(prompt, requested_model="qwen3:8b"),
        {"context_tokens": 20},
        Context(),
    )

    assert decision is None
