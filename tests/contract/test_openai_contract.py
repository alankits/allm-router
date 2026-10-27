"""Contract tests (Phase 0 acceptance): recorded OpenAI shapes through the proxy.

Every test runs against the FastAPI app with FakeAdapters — offline, fast, and
strict about the response structure agents rely on.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from router.adapters.fake import FakeAdapter
from router.api.app import create_app
from router.config import LogConfig, RouterConfig, RoutingConfig, ServerConfig, TierConfig
from router.pipeline import Runtime
from router.policy.fallback import FallbackPolicy
from router.policy.rules import RulesPolicy
from router.store.sqlite import DecisionStore

FIXTURES = Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.anyio


def _runtime(tmp_path: Path, **fake_kwargs) -> Runtime:
    config = RouterConfig(
        server=ServerConfig(),
        log=LogConfig(db_path=str(tmp_path / "router.db")),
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
    store = DecisionStore(tmp_path / "router.db")
    adapters = {"local-small": FakeAdapter(**fake_kwargs), "local-large": FakeAdapter(**fake_kwargs)}
    return Runtime(config, store, [RulesPolicy(config), FallbackPolicy(config)], adapters)


def test_basic_completion_roundtrips_agent_facing_structure(tmp_path) -> None:
    with TestClient(create_app(runtime=_runtime(tmp_path))) as client:
        body = json.loads((FIXTURES / "openai_chat_basic.json").read_text())
        resp = client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["model"] == "qwen2.5-coder:3b"
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["choices"][0]["message"]["content"]
        assert data["usage"]["prompt_tokens"] == 10
        card = resp.headers["x-router-decision"]
        assert json.loads(card)["reason"]


def test_streaming_chunks_arrive_in_order_and_terminate_well_formed(tmp_path) -> None:
    rt = _runtime(tmp_path, text="hello world!", n_chunks=4)
    with TestClient(create_app(runtime=rt)) as client:
        body = json.loads((FIXTURES / "openai_chat_basic.json").read_text())
        resp = client.post("/v1/chat/completions", json={**body, "stream": True})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [line for line in resp.text.split("\n\n") if line.startswith("data: ")]
        assert events[-1] == "data: [DONE]"
        payloads = [json.loads(e.removeprefix("data: ")) for e in events[:-1]]
        payloads = [p for p in payloads if "choices" in p]  # ignore non-JSON-strict passthrough lines
        content = "".join(
            p["choices"][0]["delta"].get("content", "") for p in payloads if p["choices"]
        )
        assert content == "hello world!"
        assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
        # decision logged with the streamed usage
        row = list(rt.store.last(1))[0]
        assert row["chosen_model"] == "qwen2.5-coder:3b"


def test_agent_strict_fields_are_forwarded_not_dropped(tmp_path) -> None:
    """tool_choice, stream_options, response_format and parallel_tool_calls survive."""
    rt = _runtime(tmp_path)
    with TestClient(create_app(runtime=rt)) as client:
        body = json.loads((FIXTURES / "openai_chat_tools.json").read_text())
        resp = client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 200
        model, forwarded = rt.adapters["local-large"].calls[-1]
        row = list(rt.store.last(1))[0]
    assert model == "qwen3:8b"
    assert forwarded["tool_choice"] == "auto"
    assert forwarded["parallel_tool_calls"] is False
    assert forwarded["response_format"] == {"type": "text"}
    assert forwarded["stream_options"] == {"include_usage": True}
    assert row["chosen_model"] == "qwen3:8b"
    assert row["source"] == "rules"


def test_models_endpoint_lists_auto_and_configured_models(tmp_path) -> None:
    with TestClient(create_app(runtime=_runtime(tmp_path))) as client:
        data = client.get("/v1/models").json()
    ids = [m["id"] for m in data["data"]]
    assert ids[0] == "auto"
    assert "qwen2.5-coder:3b" in ids and "qwen3:8b" in ids
