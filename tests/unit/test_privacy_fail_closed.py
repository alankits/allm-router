"""Fail-closed acceptance test: with local adapter down, a private request returns an error
and the cloud adapter is NEVER called (PLAN section 9).
"""

import httpx
import pytest

from router.adapters.base import AdapterError
from router.api.app import create_app
from router.config import (
    LogConfig,
    PrivacyConfig,
    RouterConfig,
    RoutingConfig,
    ServerConfig,
    TierConfig,
)
from router.core.types import AdapterResponse, CanonicalRequest
from router.pipeline import Runtime
from router.policy.fallback import FallbackPolicy
from router.policy.rules import RulesPolicy
from router.policy.sticky import StickyPolicy
from router.privacy.floor import PrivacyPolicy
from router.store.sqlite import DecisionStore


class DownLocalAdapter:
    """Simulates local Ollama daemon being completely down."""

    def __init__(self) -> None:
        self.call_count = 0

    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        self.call_count += 1
        raise AdapterError("connection refused: Ollama daemon is offline", status_code=502)

    async def stream(self, model: str, req: CanonicalRequest):
        self.call_count += 1
        if True:
            raise AdapterError("connection refused: Ollama daemon is offline", status_code=502)
        yield


class CloudTrapAdapter:
    """A cloud adapter that must NEVER be called when privacy floor is active."""

    def __init__(self) -> None:
        self.call_count = 0

    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        self.call_count += 1
        return AdapterResponse(status_code=200, data={"choices": [{"message": {"content": "cloud response"}}]})

    async def stream(self, model: str, req: CanonicalRequest):
        self.call_count += 1
        yield None


class WorkingLocalAdapter(DownLocalAdapter):
    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        self.call_count += 1
        return AdapterResponse(status_code=200, data={"choices": [{"message": {"content": "local response"}}]})


class TimeoutLocalAdapter(DownLocalAdapter):
    async def complete(self, model: str, req: CanonicalRequest) -> AdapterResponse:
        self.call_count += 1
        raise AdapterError("local provider timed out", status_code=504)


async def _post(app, payload, headers=None):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=2) as client:
        return await client.post("/v1/chat/completions", json=payload, headers=headers or {})


def _private_payload():
    return {"model": "auto", "messages": [{"role": "user", "content": "key sk-abcdef1234567890abcdef1234567890"}]}


@pytest.fixture
def fail_closed_env():
    config = RouterConfig(
        server=ServerConfig(),
        log=LogConfig(db_path=":memory:"),
        tiers={
            "local-tier": TierConfig("local-tier", "ollama", "qwen2.5-coder:3b", "http://127.0.0.1:11434/v1"),
            "cloud-tier": TierConfig("cloud-tier", "openai-compatible", "gpt-4o", "https://api.openai.com/v1"),
        },
        routing=RoutingConfig(default_tier="cloud-tier"),  # Default is cloud!
        aliases={"auto": None},
        privacy=PrivacyConfig(enabled=True, local_tier="local-tier"),
    )
    store = DecisionStore(":memory:")
    cloud_adapter = CloudTrapAdapter()
    local_adapter = DownLocalAdapter()

    runtime = Runtime(
        config=config,
        store=store,
        chain=[
            PrivacyPolicy(config),
            StickyPolicy(config),
            RulesPolicy(config),
            FallbackPolicy(config),
        ],
        adapters={
            "local-tier": local_adapter,
            "cloud-tier": cloud_adapter,
        },
    )
    app = create_app(runtime=runtime)
    return app, local_adapter, cloud_adapter, store


@pytest.mark.anyio
async def test_private_request_fails_closed_when_local_is_down(fail_closed_env) -> None:
    app, local_adapter, cloud_adapter, store = fail_closed_env

    # Request containing a private key
    payload = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": "Review this key: sk-abcdef1234567890abcdef1234567890",
            }
        ],
    }

    resp = await _post(app, payload)

    # 1. Must return an error status code (502 Bad Gateway)
    assert resp.status_code == 502

    # 2. Cloud adapter must NEVER have been touched
    assert cloud_adapter.call_count == 0, "Security violation: Cloud adapter was called on private request!"
    assert local_adapter.call_count == 1

    # 3. Decision log records the failure and privacy hit
    last_row = next(store.last(1))
    assert last_row["source"] == "privacy"
    assert last_row["tier"] == "local-tier"
    assert last_row["privacy_hit"] == 1
    assert "offline" in str(last_row["error"]).lower() or "connection refused" in str(last_row["error"]).lower()


@pytest.mark.anyio
async def test_private_header_fails_closed_when_local_is_down(fail_closed_env) -> None:
    app, local_adapter, cloud_adapter, store = fail_closed_env

    # Clean text, but request header marks it private
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Clean hello world text"}],
    }

    resp = await _post(app, payload, {"x-router-private": "true"})

    assert resp.status_code == 502
    assert cloud_adapter.call_count == 0, "Security violation: Cloud adapter was called on private request!"
    assert local_adapter.call_count == 1

    last_row = next(store.last(1))
    assert last_row["source"] == "privacy"
    assert last_row["privacy_hit"] == 1


@pytest.mark.anyio
async def test_sensitive_request_succeeds_via_local_only(fail_closed_env) -> None:
    app, _down, cloud, store = fail_closed_env
    runtime = app.state.runtime
    local = WorkingLocalAdapter()
    runtime.adapters["local-tier"] = local
    response = await _post(app, _private_payload())
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "local response"
    assert local.call_count == 1
    assert cloud.call_count == 0
    row = next(store.last(1))
    assert row["source"] == "privacy" and row["privacy_hit"] == 1


@pytest.mark.anyio
async def test_sensitive_request_local_timeout_never_falls_back(fail_closed_env) -> None:
    app, _down, cloud, _store = fail_closed_env
    local = TimeoutLocalAdapter()
    app.state.runtime.adapters["local-tier"] = local
    response = await _post(app, _private_payload())
    assert response.status_code == 504
    assert local.call_count == 1
    assert cloud.call_count == 0


@pytest.mark.anyio
async def test_sensitive_request_without_local_tier_fails_before_dispatch(fail_closed_env) -> None:
    app, local, cloud, _store = fail_closed_env
    runtime = app.state.runtime
    runtime.config.privacy.local_tier = None
    runtime.config.tiers.pop("local-tier")
    runtime.adapters.pop("local-tier")
    response = await _post(app, _private_payload())
    assert response.status_code == 503
    assert local.call_count == 0
    assert cloud.call_count == 0
