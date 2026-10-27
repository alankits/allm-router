"""Anthropic contract tests (Phase 1 acceptance): /v1/messages end to end.

The app routes to a fake OpenAI-compatible backend; requests are translated
through the canonical type and responses/events back into Anthropic shapes.
Every test runs offline.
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
    return Runtime(
        config,
        store,
        [
            __import__("router.policy.sticky", fromlist=["StickyPolicy"]).StickyPolicy(config),
            RulesPolicy(config),
            FallbackPolicy(config),
        ],
        adapters,
    )


def test_messages_non_stream_translates_to_anthropic_shape(tmp_path) -> None:
    rt = _runtime(tmp_path)
    body = {
        "model": "auto",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "Fix the failing test."}],
    }
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post("/v1/messages", json=body)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        data = resp.json()
        row = list(rt.store.last(1))[0]
    assert data["type"] == "message"
    assert data["role"] == "assistant"
    assert data["model"] == "qwen2.5-coder:3b"
    assert data["stop_reason"] == "end_turn"
    assert data["content"][0]["type"] == "text"
    assert data["usage"]["input_tokens"] == 10
    assert row["api_format"] == "anthropic"


def test_messages_with_tools_routes_and_translates(tmp_path) -> None:
    rt = _runtime(tmp_path)
    fixed = json.loads((FIXTURES / "anthropic_messages_tools.json").read_text())
    fixed["stream"] = False
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post("/v1/messages", json=fixed)
        assert resp.status_code == 200
        data = resp.json()
    # tool definitions arrive at the backend in OpenAI function form
    model, forwarded = rt.adapters["local-large"].calls[-1]  # tools rule picks local-large
    assert model == "qwen3:8b"
    assert forwarded["tools"][0] == {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project test suite",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }
    # tool_result history became role:"tool" messages with matching ids
    tool_msgs = [m for m in forwarded["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["toolu_01"]
    # response back in Anthropic shape
    assert data["type"] == "message"
    assert data["stop_reason"] == "end_turn"
    assert data["content"][0]["text"]


def test_messages_streaming_event_grammar(tmp_path) -> None:
    rt = _runtime(tmp_path, text="hello!", n_chunks=2)
    body = {
        "model": "auto",
        "max_tokens": 512,
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post("/v1/messages", json=body)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [
            (
                part.split("\n", 1)[0].removeprefix("event: "),
                json.loads(part.split("\n", 1)[1].removeprefix("data: ")),
            )
            for part in resp.text.split("\n\n")
            if part.startswith("event: ")
        ]
        row = list(rt.store.last(1))[0]
    names = [name for name, _ in events]
    assert names[0] == "message_start"
    assert "content_block_start" in names
    assert "content_block_stop" in names
    assert names.count("message_delta") == 1
    assert names[-1] == "message_stop"
    deltas = [data for _, data in events if data.get("delta", {}).get("type") == "text_delta"]
    assert "".join(d["delta"]["text"] for d in deltas) == "hello!"
    final_delta = next(data for _, data in events if data["type"] == "message_delta")
    assert final_delta["delta"]["stop_reason"] == "end_turn"
    final_stop = next(data for _, data in events if data["type"] == "message_stop")
    assert final_stop["type"] == "message_stop"
    assert row["api_format"] == "anthropic"


def test_count_tokens_estimates_without_backend(tmp_path) -> None:
    rt = _runtime(tmp_path)
    body = {"model": "auto", "max_tokens": 10, "messages": [{"role": "user", "content": "x" * 40}]}
    with TestClient(create_app(runtime=rt)) as client:
        resp = client.post("/v1/messages/count_tokens", json=body)
    assert resp.status_code == 200
    assert resp.json() == {"input_tokens": 10}
