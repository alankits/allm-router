"""Optional e2e (plan Phase 0 acceptance): real Ollama through the proxy.

Skipped automatically when no Ollama daemon is reachable on 127.0.0.1:11434 or no
model is pulled, so `pytest` stays green offline. Runs both request modes end to
end with the real OpenAI-compatible adapter (ADR 0003).
"""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from router.adapters.openai_compat import OpenAICompatAdapter
from router.api.app import create_app
from router.config import LogConfig, RouterConfig, RoutingConfig, ServerConfig, TierConfig
from router.pipeline import Runtime
from router.policy.fallback import FallbackPolicy
from router.policy.rules import RulesPolicy
from router.store.sqlite import DecisionStore

OLLAMA = "http://127.0.0.1:11434"


def _available_model() -> str | None:
    try:
        tags = httpx.get(f"{OLLAMA}/api/tags", timeout=2).json()
    except (httpx.HTTPError, ValueError):
        return None
    models = [m["name"] for m in tags.get("models", [])]
    return models[0] if models else None


available_model = _available_model()

pytestmark = pytest.mark.skipif(
    available_model is None,
    reason="no Ollama daemon or no pulled models on 127.0.0.1:11434",
)


def _runtime(tmp_path: Path, model: str) -> Runtime:
    # Both tiers point at the same available model: the plumbing, not model
    # quality, is under test here.
    config = RouterConfig(
        server=ServerConfig(),
        log=LogConfig(db_path=str(tmp_path / "router.db")),
        tiers={
            "local-small": TierConfig("local-small", "ollama", model, f"{OLLAMA}/v1"),
            "local-large": TierConfig("local-large", "ollama", model, f"{OLLAMA}/v1"),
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
    store = DecisionStore(tmp_path / "router.db")
    adapters = {
        "local-small": OpenAICompatAdapter(f"{OLLAMA}/v1"),
        "local-large": OpenAICompatAdapter(f"{OLLAMA}/v1"),
    }
    return Runtime(config, store, [RulesPolicy(config), FallbackPolicy(config)], adapters)


def test_real_ollama_completion_logged_with_usage(tmp_path) -> None:
    rt = _runtime(tmp_path, available_model)
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        row = list(rt.store.last(1))[0]
    # Thinking models spend tokens in `reasoning` before any visible `content`,
    # so assert argumentation-agnostic plumbing facts: a 200, a usage-bearing
    # decision row, no error.
    assert data.get("id")
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert row["chosen_model"] == available_model
    assert row["error"] is None
    assert row["completion_tokens"] is not None


def test_real_ollama_streaming_well_formed(tmp_path) -> None:
    rt = _runtime(tmp_path, available_model)
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "max_tokens": 256,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "Reply with exactly: hello"}],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [line for line in resp.text.split("\n\n") if line.startswith("data: ")]
        row = list(rt.store.last(1))[0]
    assert events[-1] == "data: [DONE]"
    # A thinking model may stream reasoning before visible content; the framing
    # and the log row are the invariant, not the visible text.
    assert events and row["error"] is None
