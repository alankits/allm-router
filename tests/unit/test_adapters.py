"""Adapter tests: all offline (FakeAdapter + httpx MockTransport), per the plan's working rules."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from router.adapters.base import AdapterError
from router.adapters.fake import FakeAdapter
from router.adapters.openai_compat import OpenAICompatAdapter, build_request_body
from router.core import normalize
from router.core.types import CanonicalRequest, Chunk

pytestmark = pytest.mark.anyio


def _req(stream: bool = False) -> CanonicalRequest:
    return normalize.from_openai(
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    )


async def test_fake_complete_shape_and_usage() -> None:
    fake = FakeAdapter()
    resp = await fake.complete("m1", _req())
    assert resp.status_code == 200
    assert resp.data["choices"][0]["message"]["content"] == "faked reply"
    assert resp.usage == {"prompt_tokens": 10, "completion_tokens": 5}
    assert fake.calls[0][0] == "m1"
    assert fake.calls[0][1]["model"] == "m1"


async def test_fake_stream_chunks_in_order_with_terminator() -> None:
    fake = FakeAdapter(text="abcdef", n_chunks=2)
    seen: list[Chunk] = []
    async for chunk in fake.stream("m2", _req(stream=True)):
        seen.append(chunk)
    assert len(seen) == 4
    assert [c.data["choices"][0]["delta"]["content"] for c in seen[:2]] == ["abc", "def"]
    assert seen[2].data["choices"][0]["finish_reason"] == "stop"
    assert seen[3].data is None  # [DONE]


async def test_fake_raises_for_a_failing_model() -> None:
    fake = FakeAdapter(fail_on_model="broken")
    with pytest.raises(AdapterError):
        await fake.complete("broken", _req())


def test_cost_estimates_from_price_table() -> None:
    local = {"input_price_per_mtok": 0.0, "output_price_per_mtok": 0.0}
    hosted = {"input_price_per_mtok": 0.05, "output_price_per_mtok": 0.10}
    from router.adapters.costs import estimate_cost, token_prices

    assert estimate_cost(*token_prices(local), 1000, 500) == 0.0
    # (1000 * 0.05 + 500 * 0.10) / 1_000_000 = 0.0001
    assert estimate_cost(*token_prices(hosted), 1000, 500) == pytest.approx(0.0001)
    assert estimate_cost(*token_prices(hosted), None, None) == 0.0


async def test_openai_compat_complete_with_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                        "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    adapter = OpenAICompatAdapter("http://ollama.test/v1", api_key="sk-test", transport=httpx.MockTransport(handler))
    resp = await adapter.complete("qwen2.5-coder:3b", _req())
    assert resp.status_code == 200
    assert resp.usage == {"prompt_tokens": 3, "completion_tokens": 2}
    assert captured["url"] == "http://ollama.test/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["model"] == "qwen2.5-coder:3b"


async def test_openai_compat_stream_yields_parsed_data_and_terminator() -> None:
    sse_lines = [
        'data: {"choices": [{"delta": {"content": "he"}}]}',
        'data: {"choices": [{"delta": {"content": "llo"}}]}',
        "data: [DONE]",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        async def gen() -> AsyncIterator[bytes]:
            for line_text in sse_lines:
                yield (line_text + "\n\n").encode()

        return httpx.Response(200, content=gen())

    adapter = OpenAICompatAdapter("http://ollama.test/v1", transport=httpx.MockTransport(handler))
    chunks: list[Chunk] = []
    async for chunk in adapter.stream("m", _req(stream=True)):
        chunks.append(chunk)
    assert [c.data["choices"][0]["delta"]["content"] for c in chunks[:2]] == ["he", "llo"]
    assert chunks[2].data is None
    assert chunks[2].line == "data: [DONE]"


async def test_openai_compat_maps_upstream_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    adapter = OpenAICompatAdapter("http://ollama.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(AdapterError) as excinfo:
        await adapter.complete("m", _req())
    assert excinfo.value.status_code == 429
    assert excinfo.value.data["error"]["message"] == "rate limited"


def test_build_request_body_overrides_model_only() -> None:
    req = normalize.from_openai({"model": "auto", "messages": [{"role": "user", "content": "hi"}],
                                 "tool_choice": "auto", "temperature": 0.1})
    body = build_request_body("chosen-model", req)
    assert body["model"] == "chosen-model"
    assert body["tool_choice"] == "auto"
    assert body["temperature"] == 0.1
